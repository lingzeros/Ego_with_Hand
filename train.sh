
DataHuman="datasets/bowlplace_human.hdf5"
DataRobot="datasets/bowlplace_robot.hdf5"

python egomimic/scripts/pl_train.py --config egomimic/configs/egomimic_oboo.json --dataset $DataRobot --dataset_2 $DataHuman --debug
