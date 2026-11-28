# source from ~/scripts/capstone_vision/setup
E=pipekit/envs/ws.env
L=/data/ledgers/optimize_synth.json;  W=/data/work/optimize_synth
C=/data/ledgers/compile_synth.json;   CW=/data/work/compile_synth
TL=/data/ledgers/bundle_test.json;    TW=/data/work/bundle_test
B=$(ls -d /data/bundles/local-* 2>/dev/null | tail -1)
BH=$(ls -d /data/bundles/hpc-* 2>/dev/null | tail -1); IDH=$(basename "${BH:-none}")