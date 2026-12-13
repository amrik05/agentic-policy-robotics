#!/usr/bin/env bash
# Use the matching Windows CUDA driver libraries when running under WSL.
configure_wsl_cuda() {
    if [[ ! -r /usr/lib/wsl/lib/libcuda.so.1 ]]; then return; fi
    local compiler
    local -a compilers=()
    for compiler in /usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1; do
        if [[ -r "$compiler" ]]; then compilers+=("$compiler"); fi
    done
    if [[ ${#compilers[@]} == 1 ]]; then
        export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${compilers[0]%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}
