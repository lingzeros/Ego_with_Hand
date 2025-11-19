import json
import os
import robomimic.utils.obs_utils as ObsUtils
import torch
from pytorch_lightning import Trainer, seed_everything, Callback
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.plugins.environments import SLURMEnvironment

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.file_utils as FileUtils

from egomimic.configs import config_factory
from egomimic.algo import algo_factory
from egomimic.utils.train_utils import get_exp_dir, load_data_for_training
import copy
from egomimic.utils.egomimicUtils import nds
from egomimic.pl_utils.pl_model import ModelWrapper
from egomimic.pl_utils.pl_data_utils import (
    DataModuleWrapper,
    DualDataModuleWrapper,
    get_dual_data_module,
    get_data_module,
    json_to_config,
)
import signal
import json
from datetime import timedelta
import pickle
import time
import egomimic

class PreemptionHandler(Callback):
    def __init__(self):
        super().__init__()
        signal.signal(signal.SIGUSR1, self.handle_preemption)
        signal.signal(signal.SIGUSR2, self.handle_preemption)
        self.trainer_ref = None

    def setup(self, trainer, pl_module, stage):
        # Store a reference to the trainer when it's initialized
        self.trainer_ref = trainer

    def handle_preemption(self, signum, frame):
        if self.trainer_ref is not None:
            if self.trainer_ref.global_rank == 0:
                print("Preemption signal received. Saving checkpoint.")
                print("root dir: ", self.trainer_ref.default_root_dir)
                path = os.path.join(self.trainer_ref.default_root_dir, f"models/{int(time.time())}.ckpt")
                self.trainer_ref.save_checkpoint(path)

                # make symlink from last.ckpt to this checkpoint
                last_path = os.path.join(self.trainer_ref.default_root_dir, 'models/last.ckpt')
                abs_last_path = os.path.join(egomimic.__path__[0], last_path)
                abs_path = os.path.join(egomimic.__path__[0], path)
                print(f"linking {abs_path} to {abs_last_path}")
                # os.system(f"ln -sf {abs_path} {abs_last_path}")
                if os.path.exists(abs_last_path) or os.path.islink(abs_last_path):
                    os.remove(abs_last_path)
                os.symlink(abs_path, abs_last_path)

                # Optionally, terminate the process
                # os._exit(143)
                os.system(f"scontrol requeue {os.environ['SLURM_JOB_ID']}")
            else:
                print("Exiting on non rank 0 processes")

        else:
            print("Trainer reference is not set. Cannot save checkpoint.")


def init_dataset(config, dataset_path, type, alternate_valid_path=None):
    # load basic metadata from training file
    # print("\n============= Loaded Environment Metadata =============")
    # env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=config.train.data)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=dataset_path,
        all_obs_keys=config.all_obs_keys,
        verbose=True,
        ac_key=config.train.ac_key,
    )

    # if type(env_meta) is list:
    #     env_metas = env_meta
    # else:
    #     env_metas = [env_meta]
    # create environment

    # load training data
    trainset, validset = load_data_for_training(
        config, obs_keys=shape_meta["all_obs_keys"], dataset_path=dataset_path, type=type
    )

    if alternate_valid_path is not None:
        _, validset = load_data_for_training(
            config,
            obs_keys=shape_meta["all_obs_keys"],
            dataset_path=alternate_valid_path,
            type=None
        )
        #setting type to None here, bc this type isn't necessarily same as the main DS type, so norm stats would be incorrect

    # load training data
    print("\n============= Training Dataset =============")
    print(trainset)
    print("")

    return trainset, validset, shape_meta


def eval(config, ckpt_path, type):
    resume_dir = os.path.dirname(os.path.dirname(ckpt_path))
    video_dir = os.path.join(resume_dir, "eval_videos")

    dataset_path = os.path.expanduser(config.train.data)
    ObsUtils.initialize_obs_utils_with_config(config)
    trainset, validset, shape_meta = init_dataset(config, dataset_path, type)

    train_sampler = trainset.get_dataset_sampler()
    valid_sampler = validset.get_dataset_sampler()

    datamodule = get_data_module(
        trainset, validset, train_sampler, valid_sampler, config
    )
    model = ModelWrapper.load_from_checkpoint(ckpt_path, datamodule=datamodule, config_json=json.dumps(config))
    # model=ModelWrapper(model, datamodule)
    step_log = model.custom_eval(video_dir)
    # write step_log to file

    with open(os.path.join(video_dir, "step_log.txt"), "w") as f:
        for k, v in step_log.items():
            f.write(f"{k}: {v}\n")

    print(step_log)


def train(config, ckpt_path=None):
    """
    Train a model using the algorithm.
    """
    os.environ['NCCL_BLOCKING_WAIT'] = '1'        # 设置NCCL通信等待模式（分布式训练）
    os.environ['TORCH_NCCL_BLOCKING_WAIT'] = '1'  # 设置PyTorch NCCL等待模式

    RANK = int(os.environ.get("SLURM_PROCID", "0"))   # 获取SLURM进程ID（集群环境）
    torch.set_float32_matmul_precision("medium")      # 设置浮点数矩阵乘法精度
    seed_everything(config.train.seed, workers=True)  # 设置所有随机种子确保可重现性

    if ckpt_path is not None:   # 如果提供了检查点路径，则恢复训练
        exp_dir = os.path.dirname(os.path.dirname(ckpt_path))

        log_dir, ckpt_dir, video_dir = (
            os.path.join(exp_dir, "logs"),
            os.path.join(exp_dir, "models"),
            os.path.join(exp_dir, "videos"),
        )
    else:
        print("\n============= New Training Run with Config =============")
        print(config)
        print("")
        log_dir, ckpt_dir, video_dir, time_str = get_exp_dir(config, rank=RANK)  # 创建新实验目录
        base_output_dir = os.path.join(config.train.output_dir, config.experiment.name)
        exp_dir = os.path.join(base_output_dir, time_str)

    # if config.experiment.logging.terminal_output_to_txt:
    #     # log stdout and stderr to a text file
    #     logger = PrintLogger(os.path.join(log_dir, "log.txt"))
    #     sys.stdout = logger
    #     sys.stderr = logger

    # read config to set up metadata for observation modalities (e.g. detecting rgb observations)
    ObsUtils.initialize_obs_utils_with_config(config)  # 初始化观察工具（处理RGB/深度等观察模态）

    # make sure the dataset exists 检查数据集路径是否存在
    dataset_path = os.path.expanduser(config.train.data)
    dataset_path_2 = (
        None if config.train.data_2 is None else os.path.expanduser(config.train.data_2)
    )
    if not os.path.exists(dataset_path):
        raise Exception("Dataset at provided path {} not found!".format(dataset_path))
    if dataset_path_2 and not os.path.exists(dataset_path_2):
        raise Exception("Dataset at provided path {} not found!".format(dataset_path_2))
    # 初始化训练和验证数据集
    trainset, validset, shape_meta = init_dataset(
        config, dataset_path, config.train.data_type, config.train.alternate_val,
    )
    if config.train.hdf5_normalize_obs:  # 如果需要对观察进行标准化
        print("Normalization stats for dataset 1: ", trainset.get_obs_normalization_stats())
        with open(os.path.join(log_dir, "..", "ds1_norm_stats.pkl"), "wb") as pickle_file:
            pickle.dump(trainset.get_obs_normalization_stats(), pickle_file)


    if dataset_path_2:
        config_2 = copy.deepcopy(config)
        # TODO: currently hardcoding the obs key for the second dataset
        config_2.observation.modalities.obs.rgb = (
            config_2.observation_hand.modalities.obs.rgb
        )
        config_2.observation.modalities.obs.low_dim = (
            config_2.observation_hand.modalities.obs.low_dim
        )
        config_2.train.dataset_keys = config_2.train.dataset_keys_hand
        config_2.train.ac_key = config_2.train.ac_key_hand
        config_2.train.seq_length = config_2.train.seq_length_hand
        config_2.train.hdf5_filter_key = config_2.train.hdf5_2_filter_key
        trainset_2, validset_2, _ = init_dataset(config_2, dataset_path_2, type=config.train.data_2_type)
        if config.train.hdf5_normalize_obs:
            print("Normalization stats for dataset 2: ", trainset_2.get_obs_normalization_stats())
            with open(os.path.join(log_dir, "..", "ds2_norm_stats.pkl"), "wb") as pickle_file:
                pickle.dump(trainset_2.get_obs_normalization_stats(), pickle_file)

    # save the config as a json file 将配置文件保存为JSON文件
    if RANK == 0:
        with open(os.path.join(log_dir, "..", "config.json"), "w") as outfile:
            json.dump(config, outfile, indent=4)

    # maybe retreve statistics for normalizing observations
    obs_normalization_stats = None
    # if config.train.hdf5_normalize_obs:
    #     obs_normalization_stats = trainset.get_obs_normalization_stats()

    loggers = (
        []
        if config.experiment.logging.wandb_proj_name is None
        else [
            WandbLogger(
                project=config.experiment.logging.wandb_proj_name,
                sync_tensorboard=True,
                name=config.experiment.description,
                config=config,
                save_dir=log_dir,
            )
        ]
    )

    # breakpoint()
    callbacks = [
        ModelCheckpoint(
            every_n_epochs=config.experiment.save.every_n_epochs,
            dirpath=ckpt_dir,
            save_on_train_epoch_end=True,
            filename="model_epoch_{epoch}",
            save_top_k=-1,
            save_last="link"
        ),
        PreemptionHandler()
        # ModelCheckpoint(
        #     dirpath=ckpt_dir,
        #     save_on_train_epoch_end=True,
        #     filename="model_epoch_{epoch}_{final_mse_avg:.1f}",
        #     save_top_k=3,
        #     monitor="final_mse_avg",
        #     mode="min",
        # )
    ]
    # if config.train.use_swa:
    #     callbacks.append(
    #         StochasticWeightAveraging(swa_lrs=config.algo.optim_params.policy.learning_rate.initial)
    #     )
    # 训练器设置
    trainer = Trainer(
        max_epochs=config.train.num_epochs,                             # 最大训练epoch数
        limit_train_batches=config.experiment.epoch_every_n_steps,      # batch_size
        accelerator="gpu",                                              # 使用GPU加速
        devices=config.train.gpus_per_node,                             # 每节点GPU数量
        num_nodes=config.train.num_nodes,                               # 节点数量
        logger=loggers,                                                 # 日志记录器
        default_root_dir=exp_dir,                                       # 默认根目录
        callbacks=callbacks,                                            # 回调函数
        fast_dev_run=config.train.fast_dev_run,                         # 快速开发模式
        # val_check_interval=config.experiment.validation_epoch_every_n_steps,
        check_val_every_n_epoch=config.experiment.validation_freq,      # 验证频率
        # gradient_clip_algorithm="norm",                   
        # gradient_clip_val=config.train.max_grad_norm,
        # precision=16 if config.train.amp_enabled else 32,
        precision=32,                                                   # 数值精度
        reload_dataloaders_every_n_epochs=0,                            # 数据加载器重载频率
        use_distributed_sampler=True,                                   # 使用分布式采样器
        strategy=DDPStrategy(                                           # 分布式数据并行策略
            find_unused_parameters=True,
            process_group_backend="nccl",
            timeout=timedelta(minutes=60)
        ),
        # strategy="ddp_find_unused_parameters_true",
        profiler="simple",                                               # 性能分析器
        # profiler=AdvancedProfiler(dirpath=".", filename="perf_logs")
        # if args.profiler != "none"
        # else None,
    )
    print(f"NCCL WAIT TIME: {os.environ.get('NCCL_BLOCKING_WAIT', None)}")
    print(f"NCCL WAIT TIME: {os.environ.get('TORCH_NCCL_BLOCKING_WAIT', None)}")

    train_sampler = trainset.get_dataset_sampler()   # 获取训练数据采样器
    valid_sampler = validset.get_dataset_sampler()   # 获取验证数据采样器

    if dataset_path_2 is not None:
        datamodule = get_dual_data_module(
            trainset,
            trainset_2,
            validset,
            validset_2,
            train_sampler,
            valid_sampler,
            config,
        )
    else:
        datamodule = get_data_module(
            trainset, validset, train_sampler, valid_sampler, config
        )

    # dict is picklable, so pass that to model, then create robomimic config inside model
    dataset_path = os.path.expanduser(config.train.data)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=dataset_path,
        all_obs_keys=config.all_obs_keys,
        verbose=True,
        ac_key=config.train.ac_key,
    )
    model = ModelWrapper(config.dump(), shape_meta, datamodule)
    print("\n============= Model Summary =============")
    print(model)  # print model summary
    print("")

    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=ckpt_path,
    )
