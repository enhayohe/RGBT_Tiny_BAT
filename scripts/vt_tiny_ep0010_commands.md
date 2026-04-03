# VT-Tiny ep0010 Test Command Record

Date: 2026-03-20
Workspace: /root/BAT
Test target: VT-Tiny-MOT-SOT, yaml=rgbt, epoch=10

## 1) Commands used in this test session

The following commands were executed during this session (including failed attempts and final stable path).

### 1.1 Training command used before testing

```bash
cd /root/BAT
NCCL_P2P_LEVEL=NVL python tracking/train.py --script bat --config rgbt --save_dir ./output_LinearConv1d --mode multiple --nproc_per_node 1
```

### 1.2 Test commands attempted (historical)

```bash
cd /root/BAT
CUDA_VISIBLE_DEVICES=0 NCCL_P2P_LEVEL=NVL python ./RGBT_workspace/test_rgbt_mgpus.py --script_name bat --dataset_name VT-Tiny-MOT-SOT --yaml_name rgbt --threads 1 --num_gpus 1 --epoch 10 > output_LinearConv1d/logs/test_ep0010_new.log 2>&1
```

```bash
cd /root/BAT
CUDA_VISIBLE_DEVICES=0 NCCL_P2P_LEVEL=NVL python ./RGBT_workspace/test_rgbt_mgpus.py --script_name bat --dataset_name VT-Tiny-MOT-SOT --yaml_name rgbt --threads 1 --num_gpus 1 --epoch 10 --mode sequential > output_LinearConv1d/logs/test_ep0010_new.log 2>&1
```

```bash
cd /root/BAT
CUDA_VISIBLE_DEVICES=0 NCCL_P2P_LEVEL=NVL python ./RGBT_workspace/test_rgbt_mgpus.py --script_name bat --dataset_name VT-Tiny-MOT-SOT --yaml_name rgbt --threads 8 --num_gpus 1 --epoch 10 --mode parallel > output_LinearConv1d/logs/test_ep0010_new.log 2>&1
```

```bash
cd /root/BAT
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 NCCL_P2P_LEVEL=NVL python ./RGBT_workspace/test_rgbt_mgpus.py --script_name bat --dataset_name VT-Tiny-MOT-SOT --yaml_name rgbt --threads 2 --num_gpus 1 --epoch 10 --mode parallel > output_LinearConv1d/logs/test_ep0010_new.log 2>&1
```

### 1.3 Final stable test command (recommended reuse)

```bash
cd /root/BAT
CUDA_VISIBLE_DEVICES=0 NCCL_P2P_LEVEL=NVL OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BAT_TEST_VERBOSE_CFG=0 PYTHONUNBUFFERED=1 \
python ./RGBT_workspace/test_rgbt_mgpus.py \
	--script_name bat \
	--dataset_name VT-Tiny-MOT-SOT \
	--yaml_name rgbt \
	--threads 2 \
	--num_gpus 1 \
	--epoch 10 \
	--mode parallel \
	> output_LinearConv1d/logs/test_ep0010_new.log 2>&1
```

Note:
- Current script logic auto-switches single-GPU `parallel` to `sequential` for stability.
- Current script logic auto-enables `preload=sequence` for VT-Tiny sequential mode.
- So this command keeps compatibility while using the stable optimized path.

## 2) Monitoring commands used

### 2.1 Progress monitoring

```bash
cd /root/BAT
while ps -ef | grep -E "test_rgbt_mgpus.py --script_name bat --dataset_name VT-Tiny-MOT-SOT" | grep -v grep >/dev/null; do
	c=$(find RGBT_workspace/results/VT-Tiny-MOT-SOT/rgbt -type f | wc -l)
	echo "progress_files=$c time=$(date '+%H:%M:%S')"
	sleep 120
done
```

### 2.2 GPU process check

```bash
cd /root/BAT
if command -v nvidia-smi >/dev/null 2>&1; then
	echo "\nGPU processes:"
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | cat
fi
```

### 2.3 Log tail

```bash
cd /root/BAT
tail -f output_LinearConv1d/logs/test_ep0010_new.log
```

## 3) Evaluation commands (paired with scripts/eval_vt_tiny.sh)

Pixel metrics:

```bash
cd /root/BAT
./scripts/eval_vt_tiny.sh pixel
```

Normalized metrics:

```bash
cd /root/BAT
./scripts/eval_vt_tiny.sh norm
```

## 4) End state recorded in this run

- Test process status: finished (no active `test_rgbt_mgpus.py` process)
- Result file count: 865 (VT-Tiny test split complete)

