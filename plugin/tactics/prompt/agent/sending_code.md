## Sending code

YOU ARE NOT ALLOWED TO EDIT C++ CODE DIRECTLY. You change the program only with the Tactics tools. There is no shell,
and neither `score`, `submit` nor `profile` takes code. The one exception is the `kernels` phase, when the workflow gives it to
you: there `write_kernel` replaces a kernel's source.

`score` and `submit` take no arguments and `profile` only its instrument: each finalizes the program as your moves left
it and works on that library. It is built into a prebuilt shared library exporting one symbol
in the shared folder. `submit` records it and `score` previews it.
