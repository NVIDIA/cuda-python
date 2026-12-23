// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/* Stress test: concurrent nvvmCompileProgram on independent programs.
 * Build: gcc -O1 -g -pthread nvvm_mt.c -I$CUDA/nvvm/include -L$CUDA/nvvm/lib64 -lnvvm -o nvvm_mt
 * Run:   ./nvvm_mt [threads] [iterations] [same_options(0/1)] [mixed(0/1)]
 */
#include <stddef.h>
#if defined(__has_include) && __has_include(<nvvm.h>)
#include <nvvm.h>
#else
/* Fallback so the reproducer builds without the CTK headers (CI mini CTK). */
typedef struct _nvvmProgram *nvvmProgram;
typedef int nvvmResult;
#define NVVM_SUCCESS 0
nvvmResult nvvmCreateProgram(nvvmProgram *);
nvvmResult nvvmDestroyProgram(nvvmProgram *);
nvvmResult nvvmAddModuleToProgram(nvvmProgram, const char *, size_t, const char *);
nvvmResult nvvmCompileProgram(nvvmProgram, int, const char **);
nvvmResult nvvmVerifyProgram(nvvmProgram, int, const char **);
nvvmResult nvvmGetCompiledResultSize(nvvmProgram, size_t *);
nvvmResult nvvmGetCompiledResult(nvvmProgram, char *);
nvvmResult nvvmGetProgramLogSize(nvvmProgram, size_t *);
nvvmResult nvvmGetProgramLog(nvvmProgram, char *);
const char *nvvmGetErrorString(nvvmResult);
nvvmResult nvvmVersion(int *, int *);
nvvmResult nvvmIRVersion(int *, int *, int *, int *);
#endif
#include "bitcode23.h"
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *IR_TEMPLATE =
    "target datalayout = "
    "\"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-"
    "v64:64:64-v128:128:128-n16:32:64\"\n"
    "target triple = \"nvptx64-nvidia-cuda\"\n"
    "define void @kernel() {\nentry:\n  ret void\n}\n"
    "!nvvm.annotations = !{!0}\n"
    "!0 = !{void ()* @kernel, !\"kernel\", i32 1}\n"
    "!nvvmir.version = !{!1}\n"
    "!1 = !{i32 %d, i32 0, i32 %d, i32 0}\n";

static char ir[2048];
static int iters, same_opts, mixed;
static pthread_barrier_t barrier;

static const char *OPTS[3][2] = {{NULL, NULL}, {"-opt=0", NULL}, {"-opt=3", "-g"}};
static const int NOPTS[3] = {0, 1, 2};

static void
check(nvvmResult r, const char *what, nvvmResult expect)
{
    if (r != expect) {
        fprintf(stderr, "%s: got %s\n", what, nvvmGetErrorString(r));
        exit(3);
    }
}

/* Mixed workload: text/bitcode input, compile/verify, plus error paths. */
static void *
worker(void *arg)
{
    long id = (long)arg;
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < iters; i++) {
        int k = same_opts ? 1 : (int)((id + i) % 3);
        int op = mixed ? (int)((id * 7 + i) % 5) : 0;
        int use_bc = mixed && ((id + i) & 1);
        nvvmProgram prog;
        check(nvvmCreateProgram(&prog), "create", NVVM_SUCCESS);
        if (op == 3) { /* invalid IR: compile must fail cleanly */
            const char *bad = "this is not LLVM IR";
            check(nvvmAddModuleToProgram(prog, bad, strlen(bad), "bad.ll"), "add-bad", NVVM_SUCCESS);
            nvvmResult r = nvvmCompileProgram(prog, 0, NULL);
            if (r == NVVM_SUCCESS) {
                fprintf(stderr, "bad IR compiled?\n");
                exit(3);
            }
            size_t n;
            nvvmGetProgramLogSize(prog, &n);
            char *l = malloc(n);
            nvvmGetProgramLog(prog, l);
            free(l);
        }
        else if (op == 4) { /* no module: must fail cleanly */
            nvvmResult r = nvvmCompileProgram(prog, 0, NULL);
            if (r == NVVM_SUCCESS) {
                fprintf(stderr, "empty compiled?\n");
                exit(3);
            }
        }
        else {
            if (use_bc)
                check(nvvmAddModuleToProgram(prog, (const char *)BITCODE, sizeof BITCODE, "m.bc"), "add", NVVM_SUCCESS);
            else
                check(nvvmAddModuleToProgram(prog, ir, strlen(ir), "m.ll"), "add", NVVM_SUCCESS);
            if (op == 2) {
                check(nvvmVerifyProgram(prog, NOPTS[k], OPTS[k]), "verify", NVVM_SUCCESS);
            }
            else {
                check(nvvmCompileProgram(prog, NOPTS[k], OPTS[k]), "compile", NVVM_SUCCESS);
                size_t sz;
                nvvmGetCompiledResultSize(prog, &sz);
                char *buf = malloc(sz);
                nvvmGetCompiledResult(prog, buf);
                free(buf);
                size_t n;
                nvvmGetProgramLogSize(prog, &n);
                char *l = malloc(n);
                nvvmGetProgramLog(prog, l);
                free(l);
            }
        }
        nvvmDestroyProgram(&prog);
    }
    return NULL;
}

int
main(int argc, char **argv)
{
    int nthreads = argc > 1 ? atoi(argv[1]) : 16;
    iters = argc > 2 ? atoi(argv[2]) : 200;
    same_opts = argc > 3 ? atoi(argv[3]) : 0;
    mixed = argc > 4 ? atoi(argv[4]) : 0;
    int major, minor, dmajor, dminor, vmaj, vmin;
    nvvmIRVersion(&major, &minor, &dmajor, &dminor);
    nvvmVersion(&vmaj, &vmin);
    snprintf(ir, sizeof ir, IR_TEMPLATE, major, dmajor);
    printf(
        "libNVVM %d.%d, IR %d.%d/%d.%d; %d threads x %d iters, same_opts=%d mixed=%d\n",
        vmaj,
        vmin,
        major,
        minor,
        dmajor,
        dminor,
        nthreads,
        iters,
        same_opts,
        mixed
    );
    pthread_t *t = malloc(sizeof(pthread_t) * nthreads);
    pthread_barrier_init(&barrier, NULL, nthreads);
    for (long i = 0; i < nthreads; i++) pthread_create(&t[i], NULL, worker, (void *)i);
    for (int i = 0; i < nthreads; i++) pthread_join(t[i], NULL);
    puts("OK");
    return 0;
}
