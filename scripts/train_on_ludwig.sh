#!/bin/sh
# Wait until a GPU on ludwig is idle, train both models there in parallel, and copy the results back.
# An idle GPU means under 1.5 GB in use and under 10 % utilisation, so nobody else's job is slowed.
R=/data1/thesis-prashant/portfolio_edge_defect
PY=/data3/conda/envs/prash/yolo_master/bin/python
HOST=ludwig.outside
LOCAL=$(cd "$(dirname "$0")/.." && pwd)
tries=0
while [ $tries -lt 72 ]; do                      # up to 12 hours, one look every 10 minutes
    idle=$(ssh -o BatchMode=yes -o ConnectTimeout=15 $HOST \
        "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits" 2>/dev/null \
        | awk -F', ' '$2 < 1500 && $3 < 10 {print $1}' | tr '\n' ' ')
    gpu=$(echo $idle | awk '{print $1}')
    if [ -n "$gpu" ]; then
        # Both models train at the same time: on two idle GPUs if there are two, else together on one.
        gpu2=$(echo $idle | awk '{print ($2 == "" ? $1 : $2)}')
        echo "idle GPUs: $idle -> yolo11n on $gpu, yolo11s on $gpu2, starting at $(date)"
        ssh -o BatchMode=yes $HOST "cd $R && \
            (CUDA_VISIBLE_DEVICES=$gpu $PY scripts/02_train.py --model yolo11n --epochs 80 --device 0 --workers 8 > runs/train_yolo11n.log 2>&1 &) ; \
            CUDA_VISIBLE_DEVICES=$gpu2 $PY scripts/02_train.py --model yolo11s --epochs 80 --device 0 --workers 8 > runs/train_yolo11s.log 2>&1 ; \
            while pgrep -u prash -f 'scripts/02_train.py --model yolo11n' > /dev/null; do sleep 10; done; \
            tail -c 300 runs/train_yolo11n.log; tail -c 300 runs/train_yolo11s.log"
        mkdir -p "$LOCAL/runs"
        rsync -az --exclude '*.pt' $HOST:$R/runs/ "$LOCAL/runs/"
        for m in yolo11n yolo11s; do
            mkdir -p "$LOCAL/runs/$m/weights"
            rsync -az $HOST:$R/runs/$m/weights/best.pt "$LOCAL/runs/$m/weights/best.pt"
        done
        echo "TRAINED at $(date)"
        exit 0
    fi
    tries=$((tries + 1))
    sleep 600
done
echo "NO_FREE_GPU after 12 hours"
exit 1
