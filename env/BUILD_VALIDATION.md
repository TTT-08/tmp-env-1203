# Build and launch checks

The A800 build machine used GCC 11.4.0 and CUDA Toolkit 12.8 for the checks in this revision.

| Check | Result |
| --- | --- |
| Python bytecode compilation | Passed for 73 source files |
| Bash syntax | Passed for 17 scripts |
| Selector behavior | Host tests passed for both tie-break policies, the default, the 3% band and a workspace budget |
| Runtime counters | Host tests passed for VMM accounting, exact key deduplication and selected slice maxima |
| Runtime compilation | Passed for 12 relevant C++ objects |
| CUDA and profiling | The common codec adapter compiled for sm_90. The CUPTI probe compiled and linked with the Toolkit's headers and libraries |
| Experiment logic | The default dry run emits 237 fixed conditions plus the boundary-selection plan. Fixture checks covered the interval, boundary and report calculations |

These checks exercise the changed sources and do not include a complete relink of every transport library or GPU benchmark runs. Use the H20 environment check and the small smoke suite before collecting results.
