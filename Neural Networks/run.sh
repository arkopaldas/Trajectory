for N in 10 100 1000 10000 100000; do
  DATASET_SIZE=$N python train_all.py
done