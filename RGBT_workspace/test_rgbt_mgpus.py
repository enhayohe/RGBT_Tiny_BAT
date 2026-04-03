import os
import cv2
import sys
from os.path import join, isdir, abspath, dirname
import numpy as np
import argparse
prj = join(dirname(__file__), '..')
if prj not in sys.path:
    sys.path.append(prj)

from lib.test.tracker.ostrack import OSTrack
from lib.test.tracker.bat import BATTrack
import lib.test.parameter.bat as rgbt_adapter_params
import multiprocessing
import torch
from lib.train.dataset.depth_utils import get_x_frame
import time


_TRACKER_CACHE = {}


def preload_frames(rgb_img_list, t_img_list, x_type):
    """Preload one sequence frames into RAM to reduce disk I/O during tracking."""
    return [get_x_frame(rgb_path, t_path, dtype=x_type) for rgb_path, t_path in zip(rgb_img_list, t_img_list)]


def genConfig(seq_path, set_type):
    if set_type == 'RGBT234':
        ############################################  have to refine #############################################
        RGB_img_list = sorted([seq_path + '/visible/' + p for p in os.listdir(seq_path + '/visible') if os.path.splitext(p)[1] == '.jpg'])
        T_img_list = sorted([seq_path + '/infrared/' + p for p in os.listdir(seq_path + '/infrared') if os.path.splitext(p)[1] == '.jpg'])

        RGB_gt = np.loadtxt(seq_path + '/visible.txt', delimiter=',')
        T_gt = np.loadtxt(seq_path + '/infrared.txt', delimiter=',')

    elif set_type == 'DroneT':
            ############################################  have to refine #############################################
            RGB_img_list = sorted([seq_path + '/rgb/' + p for p in os.listdir(seq_path + '/rgb') if
                                   os.path.splitext(p)[1] == '.jpg'])
            T_img_list = sorted([seq_path + '/ir/' + p for p in os.listdir(seq_path + '/ir') if
                                 os.path.splitext(p)[1] == '.jpg'])

            RGB_gt = np.loadtxt(seq_path + '/rgb.txt', delimiter=',')
            T_gt = np.loadtxt(seq_path + '/ir.txt', delimiter=',')

    elif set_type == 'GTOT':
        ############################################  have to refine #############################################
        RGB_img_list = sorted([seq_path + '/v/' + p for p in os.listdir(seq_path + '/v') if os.path.splitext(p)[1] == '.png'])
        T_img_list = sorted([seq_path + '/i/' + p for p in os.listdir(seq_path + '/i') if os.path.splitext(p)[1] == '.png'])

        RGB_gt = np.loadtxt(seq_path + '/groundTruth_v.txt', delimiter=' ')
        T_gt = np.loadtxt(seq_path + '/groundTruth_i.txt', delimiter=' ')

        x_min = np.min(RGB_gt[:,[0,2]],axis=1)[:,None]
        y_min = np.min(RGB_gt[:,[1,3]],axis=1)[:,None]
        x_max = np.max(RGB_gt[:,[0,2]],axis=1)[:,None]
        y_max = np.max(RGB_gt[:,[1,3]],axis=1)[:,None]
        RGB_gt = np.concatenate((x_min, y_min, x_max-x_min, y_max-y_min),axis=1)

        x_min = np.min(T_gt[:,[0,2]],axis=1)[:,None]
        y_min = np.min(T_gt[:,[1,3]],axis=1)[:,None]
        x_max = np.max(T_gt[:,[0,2]],axis=1)[:,None]
        y_max = np.max(T_gt[:,[1,3]],axis=1)[:,None]
        T_gt = np.concatenate((x_min, y_min, x_max-x_min, y_max-y_min),axis=1)
    
    elif set_type == 'LasHeR':
        RGB_img_list = sorted([seq_path + '/visible/' + p for p in os.listdir(seq_path + '/visible') if p.endswith(".jpg")])
        T_img_list = sorted([seq_path + '/infrared/' + p for p in os.listdir(seq_path + '/infrared') if p.endswith(".jpg")])

        RGB_gt = np.loadtxt(seq_path + '/visible.txt', delimiter=',')
        T_gt = np.loadtxt(seq_path + '/infrared.txt', delimiter=',')

    elif set_type == 'VT-Tiny-MOT-SOT':
        RGB_img_list = sorted([seq_path + '/visible/' + p for p in os.listdir(seq_path + '/visible') if p.endswith(".jpg")])
        T_img_list = sorted([seq_path + '/infrared/' + p for p in os.listdir(seq_path + '/infrared') if p.endswith(".jpg")])

        RGB_gt = np.loadtxt(seq_path + '/visible.txt', delimiter=',')
        T_gt = np.loadtxt(seq_path + '/infrared.txt', delimiter=',')

    elif 'VTUAV' in set_type:
        RGB_img_list = sorted([seq_path + '/rgb/' + p for p in os.listdir(seq_path + '/rgb') if p.endswith(".jpg")])
        T_img_list = sorted([seq_path + '/ir/' + p for p in os.listdir(seq_path + '/ir') if p.endswith(".jpg")])

        RGB_gt = np.loadtxt(seq_path + '/rgb.txt', delimiter=' ')
        T_gt = np.loadtxt(seq_path + '/ir.txt', delimiter=' ')

    return RGB_img_list, T_img_list, RGB_gt, T_gt


def run_sequence(seq_name, seq_home, dataset_name, yaml_name, num_gpu=1, epoch=300, debug=0, script_name='adapter', preload='none', preloaded_images=None):
    #if 'VTUAV' in dataset_name:
    #    print(seq_name)
    #    seq_txt = seq_name.split('/')[1]
    #else:
    seq_txt = seq_name
    # save_name = '{}_ep{}'.format(yaml_name, epoch)
    save_name = '{}'.format(yaml_name)
    save_path = f'./RGBT_workspace/results/{dataset_name}/' + save_name +  '/' + seq_txt + '.txt'
    save_folder = f'./RGBT_workspace/results/{dataset_name}/' + save_name
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    if os.path.exists(save_path):
        if os.environ.get('BAT_TEST_PRINT_SKIP', '0') == '1':
            print(f'-1 {seq_name}')
        return
    try:
        worker_name = multiprocessing.current_process().name
        worker_id = int(worker_name[worker_name.find('-') + 1:]) - 1
        gpu_id = worker_id % num_gpu
        torch.cuda.set_device(gpu_id)
    except:
        pass

    if script_name == 'bat':
        # Reuse initialized tracker in each worker process to avoid per-sequence checkpoint reload.
        cache_key = (script_name, yaml_name, int(epoch), int(gpu_id) if 'gpu_id' in locals() else 0)
        tracker = _TRACKER_CACHE.get(cache_key)
        if tracker is None:
            params = rgbt_adapter_params.parameters(yaml_name, epoch)
            mmtrack = BATTrack(params)
            tracker = BAT_RGBT(tracker=mmtrack)
            _TRACKER_CACHE[cache_key] = tracker

    seq_path = seq_home + '/' + seq_name
    print('——————————Process sequence: '+seq_name +'——————————————')
    RGB_img_list, T_img_list, RGB_gt, T_gt = genConfig(seq_path, dataset_name)
    x_type = getattr(tracker.tracker.cfg.DATA, 'XTYPE', 'rgbrgb')

    images = preloaded_images
    if images is None and preload == 'sequence':
        t0 = time.time()
        images = preload_frames(RGB_img_list, T_img_list, x_type)
        print(f'[preload] {seq_name}: loaded {len(images)} frames in {time.time() - t0:.2f}s')

    if len(RGB_img_list) == len(RGB_gt):
        result = np.zeros_like(RGB_gt)
    else:
        result = np.zeros((len(RGB_img_list), 4), dtype=RGB_gt.dtype)
    result[0] = np.copy(RGB_gt[0])
    toc = 0
    for frame_idx, (rgb_path, T_path) in enumerate(zip(RGB_img_list, T_img_list)):
        tic = cv2.getTickCount()
        image = images[frame_idx] if images is not None else get_x_frame(rgb_path, T_path, dtype=x_type)
        if frame_idx == 0:
            # initialization
            tracker.initialize(image, RGB_gt[0].tolist())  # xywh
        elif frame_idx > 0:
            # track
            region, confidence = tracker.track(image)  # xywh
            result[frame_idx] = np.array(region)
        toc += cv2.getTickCount() - tic
    toc /= cv2.getTickFrequency()
    if not debug:
        np.savetxt(save_path, result)
    print('{} , fps:{}'.format(seq_name, frame_idx / toc))


class BAT_RGBT(object):
    def __init__(self, tracker):
        self.tracker = tracker

    def initialize(self, image, region):
        self.H, self.W, _ = image.shape
        gt_bbox_np = np.array(region).astype(np.float32)
        
        init_info = {'init_bbox': list(gt_bbox_np)}  # input must be (x,y,w,h)
        self.tracker.initialize(image, init_info)

    def track(self, img_RGB):
        '''TRACK'''
        outputs = self.tracker.track(img_RGB)
        pred_bbox = outputs['target_bbox']
        pred_score = outputs['best_score']
        return pred_bbox, pred_score


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run tracker on RGBT dataset.')
    parser.add_argument('--script_name', type=str, default='adapter', help='Name of tracking method(ostrack, adapter, ftuning).')
    parser.add_argument('--yaml_name', type=str, default='ostrack_ce_ep60_adapter_iv21b_wofovea_8_onlylasher_2xa100_rgbt', help='Name of tracking method.')  # vitb_256_mae_ce_32x4_ep300 vitb_256_mae_ce_32x4_ep60_adapter_i32v21_onlylasher_rgbt
    parser.add_argument('--dataset_name', type=str, default='LasHeR', help='Name of dataset (GTOT,RGBT234,LasHeR,VTUAVST,VTUAVLT).')
    parser.add_argument('--threads', default=1, type=int, help='Number of threads')   #################################-------------------------------##################
    parser.add_argument('--num_gpus', default=torch.cuda.device_count(), type=int, help='Number of gpus')
    parser.add_argument('--epoch', default=60, type=int, help='epochs of ckpt')
    parser.add_argument('--mode', default='parallel', type=str, help='sequential or parallel')
    parser.add_argument('--debug', default=0, type=int, help='to vis tracking results')
    parser.add_argument('--video', default='', type=str, help='specific video name')
    parser.add_argument('--preload', default='none', choices=['none', 'sequence', 'all'],
                        help='Frame preload mode: none | sequence | all (all only in sequential mode)')
    args = parser.parse_args()

    # Single-GPU parallel workers often contend for VRAM/compute and reduce FPS.
    # Default to sequential on one GPU unless user explicitly forces parallel.
    force_parallel = os.environ.get('BAT_TEST_FORCE_PARALLEL', '0') == '1'
    if args.mode == 'parallel' and args.num_gpus <= 1 and not force_parallel:
        print('[perf] single GPU detected: switch mode parallel -> sequential for stable FPS and lower memory.')
        args.mode = 'sequential'
        args.threads = 1

    # Keep CPU usage stable when using multi-process testing.
    if os.environ.get('OMP_NUM_THREADS') is None:
        os.environ['OMP_NUM_THREADS'] = '1'
    if os.environ.get('MKL_NUM_THREADS') is None:
        os.environ['MKL_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    if hasattr(torch, 'set_num_interop_threads'):
        torch.set_num_interop_threads(1)

    yaml_name = args.yaml_name
    dataset_name = args.dataset_name
    # path initialization
    seq_list = None
    if dataset_name == 'GTOT':
        seq_home = '/home/lz/Videos/GTOT'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home,f))]
        seq_list.sort()
    elif dataset_name == 'RGBT234':
        seq_home = '/root/RGB_T234'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home,f))]
        seq_list.sort()
    elif dataset_name == 'DroneT':
        seq_home = '/root/nas-resource-linkdata/DroneT'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home, f))]
        seq_list.sort()
    elif dataset_name == 'LasHeR':
        seq_home = '/root/LasHeR/TestingSet'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home,f))]
        seq_list.sort()
    elif dataset_name == 'VT-Tiny-MOT-SOT':
        seq_home = '/root/BAT/data/VT-Tiny-MOT-SOT/test'
        seq_list = [f for f in os.listdir(seq_home) if isdir(join(seq_home, f))]
        seq_list.sort()
    elif dataset_name == 'VTUAVST':
        seq_home = '/root/nas-resource-linkdata/VTUAV/test/short-term'
        with open(join(join(seq_home, 'VTUAV-ST.txt')), 'r') as f:
            seq_list = f.read().splitlines()
    elif dataset_name == 'VTUAVLT':
        seq_home = '/root/nas-resource-linkdata/VTUAV/test/long-term'
        with open(join(seq_home, 'VTUAV-LT.txt'), 'r') as f:
            seq_list = f.read().splitlines()
    else:
        raise ValueError("Error dataset!")

    # For VT-Tiny single-process testing, sequence preload significantly reduces
    # frame I/O overhead and improves FPS stability.
    if dataset_name == 'VT-Tiny-MOT-SOT' and args.mode == 'sequential' and args.preload == 'none':
        args.preload = 'sequence'
        print('[perf] enable preload=sequence for VT-Tiny sequential test.')

    start = time.time()
    save_name = '{}'.format(args.yaml_name)
    result_dir = f'./RGBT_workspace/results/{dataset_name}/{save_name}'
    os.makedirs(result_dir, exist_ok=True)
    seq_list_all = seq_list
    seq_list = [s for s in seq_list_all if not os.path.exists(os.path.join(result_dir, s + '.txt'))]
    print(f'[resume] total={len(seq_list_all)} pending={len(seq_list)} done={len(seq_list_all) - len(seq_list)}')

    if args.mode == 'parallel':
        preload_mode = args.preload if args.preload != 'all' else 'sequence'
        if args.preload == 'all':
            print('[preload] mode=all is not supported in parallel mode, fallback to sequence mode.')
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug,
                          args.script_name, preload_mode, None) for s in seq_list]
        multiprocessing.set_start_method('spawn', force=True)
        with multiprocessing.Pool(processes=args.threads) as pool:
            pool.starmap(run_sequence, sequence_list)
    else:
        seq_list = [args.video] if args.video != '' else seq_list
        preloaded_map = {}
        if args.preload == 'all':
            # Global preload for single-process evaluation. This can use a lot of RAM.
            x_type = 'rgbrgb'
            t0 = time.time()
            total_frames = 0
            for s in seq_list:
                seq_path = seq_home + '/' + s
                rgb_list, t_list, _, _ = genConfig(seq_path, dataset_name)
                preloaded_map[s] = preload_frames(rgb_list, t_list, x_type)
                total_frames += len(preloaded_map[s])
            print(f'[preload] loaded {total_frames} frames for {len(seq_list)} sequences in {time.time() - t0:.2f}s')

        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus, args.epoch, args.debug,
                          args.script_name, ('none' if args.preload == 'all' else args.preload),
                          preloaded_map.get(s, None)) for s in seq_list]
        for seqlist in sequence_list:
            run_sequence(*seqlist)
    print(f"Totally cost {time.time()-start} seconds!")
