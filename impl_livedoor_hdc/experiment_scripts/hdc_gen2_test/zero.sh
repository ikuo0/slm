bash impl_livedoor_hdc/src/batch/run_all.sh \
  --vocab-size 24576 --weight inverse \
  --hdc-dim 0 --hdc-context-length 1000 --seed 42 \
  --hidden-param 1024,relu --hidden-param 1024,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --epochs 100 --min-delta 0.0001 --patience 10 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_gen2_test/hdc_0"
