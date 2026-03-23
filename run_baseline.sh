
#python run_parallel_baseline.py

#python -m scripts.train --seed 1 \
#               --env MiniGrid-GoToDoor-5x5-v0 \
#               --model 25-09-12-10-51-26 \
#               --text \
#               --fi \
#               --log-dir storage\\GoToDoor\\ppo\\baseline\\25-09-12-10-51-26 \
#               --algo ppo \
#               --frames 20000 \
#               --kernel-size 2 \
#               --conv-depth 1 \
#               --first-channel 64 \
#               --pooling-layer 0 \
#               --pooling-type avg \
#               --conv-ac sigmoid \
#               --word-embedding-size 64 \
#               --text-embedding-size 512 \
#               --text-depth 3 \
#               --dropout 0.1 \
#               --fusion-mode bilinear \
#               --embedding-size 512 \
#               --fusion-ac elu \
#               --hidden-size 128

python main.py --seed 1 \
               --env MiniGrid-GoToDoor-5x5-v0 \
               --model GoToDoor \
               --text \
               --fi \
               --algo ppo \
               --frames 20000 \
               --kernel-size 2 \
               --conv-depth 2 \
               --first-channel 64 \
               --pooling-layer 0 \
               --pooling-type avg \
               --conv-ac sigmoid \
               --word-embedding-size 64 \
               --text-embedding-size 512 \
               --text-depth 3 \
               --dropout 0.1 \
               --fusion-mode bilinear \
               --embedding-size 512 \
               --fusion-ac elu \
               --hidden-size 128