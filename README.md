# Symbol Elimination Archiver, Mode 20

The encoder and decoder use SE20 version 9. The encoder applies one cyclic BWT
to the input, eliminates bytes in ascending frequency order, and arithmetic-codes
the resulting zero-run and one-run lengths. The decoder restores the eliminated
bytes in reverse order and checks the output checksum after the inverse BWT.

## Build on Windows

Use 64-bit MinGW-w64 with C++17 support. In Code::Blocks, open
`DistanceEntropy.cbp`, select **Release**, and choose **Build → Rebuild**.
The project compiles `space_entropy.cpp` as C++ and `libsais/libsais.c` as C.
The bundled libsais 2.12.1 provides both cyclic BWT operations.

For a command-line build, put your MinGW-w64 `bin` directory on `PATH`
and run `build_windows.bat` from Command Prompt. Run the built program
from the project directory.

~~~cmd
bin\Release\DistanceEntropy.exe --build-info
bin\Release\DistanceEntropy.exe 20 encode input.bin input.se20
bin\Release\DistanceEntropy.exe 20 decode input.se20 restored.bin
~~~

## Build on Linux

Install GCC, G++, and GNU Make. On Debian or Ubuntu, these are available in
`build-essential`. Run the following commands from the project directory.

~~~sh
make
./space_entropy --build-info
./space_entropy 20 encode input.bin input.se20
./space_entropy 20 decode input.se20 restored.bin
~~~

`20 INPUT` also compresses a file, with the default archive name
`INPUT.mode20.se20`. Use `--help` for the optional encoding settings.
Encoding prints the archive size and the time spent in each stage.
The input limit is 2,147,483,647 bytes, with memory use depending on the input.

The C++ file contains the bit I/O, regional model selection, arithmetic coding,
archive framing, and command-line interface. Keep the Release optimization flags
and ordinary floating-point semantics when building the codec.
