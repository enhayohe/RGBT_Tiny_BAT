from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.bat.config import cfg, update_config_from_file


def parameters(yaml_name: str, epoch=None):
    params = TrackerParams()
    prj_dir = env_settings().prj_dir
    save_dir = env_settings().save_dir
    # update default config from yaml file
    yaml_file = os.path.join(prj_dir, 'experiments/bat/%s.yaml' % yaml_name)
    update_config_from_file(yaml_file)
    params.cfg = cfg
    if os.environ.get("BAT_TEST_VERBOSE_CFG", "0") == "1":
        print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path: prefer explicit epoch from arg or cfg.TEST.EPOCH, otherwise fall back to models folder
    epoch_to_use = epoch if epoch is not None else getattr(cfg.TEST, "EPOCH", None)
    checkpoint = None
    if epoch_to_use is not None:
        cand = os.path.join(save_dir, "checkpoints/train/bat/%s/BATrack_ep%04d.pth.tar" % (yaml_name, epoch_to_use))
        if os.path.isfile(cand):
            checkpoint = cand
    if checkpoint is None:
        checkpoint = os.path.join(prj_dir, "models/BAT_%s.pth" % yaml_name)
    params.checkpoint = checkpoint
    # whether to save boxes from all queries
    params.save_all_boxes = False

    return params
