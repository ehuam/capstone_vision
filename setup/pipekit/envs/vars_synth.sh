# source from ~/scripts/capstone_vision/setup:  source pipekit/envs/vars_synth.sh
E=pipekit/envs/ws.env
L=/data/ledgers/optimize_synth.json;  W=/data/work/optimize_synth
C=/data/ledgers/compile_synth.json;   CW=/data/work/compile_synth
TL=/data/ledgers/bundle_test.json;    TW=/data/work/bundle_test
# newest HPC bundle, picked up each time you source this file
B=$(ls -d /data/bundles/hpc-* 2>/dev/null | tail -1); ID=$(basename "${B:-none}")