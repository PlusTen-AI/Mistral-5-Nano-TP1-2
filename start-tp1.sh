#!/bin/bash
# ./start-tp1.sh [start] | restart | status | logs [N] | check | download … — ./start.sh on this one node (TP1:
# cluster.world 1, the whole model on its GPU; the worker settings are not read). Same commands and options; stop: ./stop.sh.
. "$(dirname "$0")/tools/names.sh" && export "${N_ENV}_CLUSTER_WORLD=1" && exec "$(dirname "$0")/start.sh" "$@"
