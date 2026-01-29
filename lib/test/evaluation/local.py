from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    base_dir = '/root/BAT'
    data_root = f"{base_dir}/data"

    settings.davis_dir = ''
    settings.got10k_lmdb_path = f"{data_root}/got10k_lmdb"
    settings.got10k_path = f"{data_root}/got10k"
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = f"{data_root}/itb"
    settings.lasot_extension_subset_path_path = f"{data_root}/lasot_extension_subset"
    settings.lasot_lmdb_path = f"{data_root}/lasot_lmdb"
    settings.lasot_path = f"{data_root}/lasot"
    settings.network_path = f"{base_dir}/output/test/networks"
    settings.nfs_path = f"{data_root}/nfs"
    settings.otb_path = f"{data_root}/otb"
    settings.prj_dir = base_dir
    settings.result_plot_path = f"{base_dir}/output/test/result_plots"
    settings.results_path = f"{base_dir}/output/test/tracking_results"
    settings.save_dir = f"{base_dir}/output"
    settings.segmentation_path = f"{base_dir}/output/test/segmentation_results"
    settings.tc128_path = f"{data_root}/TC128"
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = f"{data_root}/tnl2k"
    settings.tpl_path = ''
    settings.trackingnet_path = f"{data_root}/trackingnet"
    settings.uav_path = f"{data_root}/uav"
    settings.vot18_path = f"{data_root}/vot2018"
    settings.vot22_path = f"{data_root}/vot2022"
    settings.vot_path = f"{data_root}/VOT2019"
    settings.youtubevos_dir = ''

    return settings

