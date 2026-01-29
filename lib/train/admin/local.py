class EnvironmentSettings:
    def __init__(self):
        base_dir = '/root/BAT'
        data_root = f"{base_dir}/data"

        self.workspace_dir = base_dir
        self.tensorboard_dir = f"{base_dir}/output/tensorboard"
        self.pretrained_networks = f"{base_dir}/pretrained"

        self.got10k_val_dir = f"{data_root}/got10k/val"
        self.lasot_lmdb_dir = f"{data_root}/lasot_lmdb"
        self.got10k_lmdb_dir = f"{data_root}/got10k_lmdb"
        self.trackingnet_lmdb_dir = f"{data_root}/trackingnet_lmdb"
        self.coco_lmdb_dir = f"{data_root}/coco_lmdb"
        self.coco_dir = f"{data_root}/coco"
        self.lasot_dir = f"{data_root}/lasot"
        self.got10k_dir = f"{data_root}/got10k/train"
        self.trackingnet_dir = f"{data_root}/trackingnet"
        self.depthtrack_dir = f"{data_root}/depthtrack/train"
        self.lasher_dir = f"{data_root}/LasHeR/TrainingSet"
        self.visevent_dir = f"{data_root}/visevent/train"
