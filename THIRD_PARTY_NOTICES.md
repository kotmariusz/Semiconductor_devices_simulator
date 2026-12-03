# Third-party notices

SemiSim 3D's own source code - everything in this repository - is under the
MIT licence ([LICENSE](LICENSE)). No third-party source code is copied into
it. This page lists what other people's work goes into what we distribute,
under which terms.

## The ready-made Windows core (release zip)

`SemiSim3D-<version>-windows-x64.zip` carries `semiconductor_core.dll`,
compiled from `semiconductor_3d.c` with MinGW-w64 GCC (`semibuild.py
--cross` on Linux, or WinLibs on Windows). It is linked statically, so it
contains parts of these runtime libraries:

| Library | What it does in the core | Licence |
|---|---|---|
| GCC runtime: libgcc, libgomp | compiler support routines; OpenMP threads | GPL-3.0 with the GCC Runtime Library Exception 3.1 |
| mingw-w64 runtime (CRT start-up code, libmingwex) | the Windows C runtime glue | Zope Public License 2.1; parts public domain or under other permissive licences |
| winpthreads (mingw-w64) | POSIX threads on Windows, used by libgomp | MIT (expat); `pthread.h` BSD-3-Clause (Lockless Inc.); one file BSD-3-Clause (University of California) |

**GCC runtime libraries.** The GCC Runtime Library Exception lets a program
compiled with GCC carry these libraries under any licence. There is no
notice requirement; it is listed here for completeness. Text:
https://www.gnu.org/licenses/gcc-exception-3.1.html. Source:
https://gcc.gnu.org.

**mingw-w64 runtime.** Copyright (c) 2009-2016 the mingw-w64 project.
Source: https://www.mingw-w64.org.

> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> 1. Redistributions in source code must retain the accompanying copyright
>    notice, this list of conditions, and the following disclaimer.
> 2. Redistributions in binary form must reproduce the accompanying copyright
>    notice, this list of conditions, and the following disclaimer in the
>    documentation and/or other materials provided with the distribution.
> 3. Names of the copyright holders must not be used to endorse or promote
>    products derived from this software without prior written permission
>    from the copyright holders.
> 4. The right to distribute this software or to use it for any purpose does
>    not give you the right to use Servicemarks (sm) or Trademarks (tm) of
>    the copyright holders. Use of them is covered by separate agreement with
>    the copyright holders.
> 5. If any files are modified, you must cause the modified files to carry
>    prominent notices stating that you changed the files and the date of any
>    change.
>
> Disclaimer
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
> EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
> DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
> (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
> LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
> ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
> (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
> THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

**winpthreads.** Copyright (c) 2011-2016 the mingw-w64 project.

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to
> deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
> sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
> IN THE SOFTWARE.

`pthread.h` and `pthread_compat.h` of winpthreads: Copyright (c) 2010
Lockless Inc. `src/libgcc/dll_math.c` of winpthreads: Copyright (c) 1992,
1993 The Regents of the University of California. Both are under the BSD
3-Clause licence:

> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> 1. Redistributions of source code must retain the above copyright notice,
>    this list of conditions and the following disclaimer.
> 2. Redistributions in binary form must reproduce the above copyright
>    notice, this list of conditions and the following disclaimer in the
>    documentation and/or other materials provided with the distribution.
> 3. Neither the name of the copyright holder (Lockless Inc.; the University)
>    nor the names of its contributors may be used to endorse or promote
>    products derived from this software without specific prior written
>    permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
> AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
> IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
> ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
> LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
> CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
> SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
> INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
> CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
> ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
> POSSIBILITY OF SUCH DAMAGE.

A core you build yourself (`install.sh`, `install.bat` from a source
checkout, `semibuild.py`) links the same kind of runtime from your own
compiler; nothing of it is in this repository.

## Python packages the program uses

They are installed by `pip` (`requirements.txt`), not distributed with
SemiSim 3D:

| Package | Use | Licence |
|---|---|---|
| NumPy (https://numpy.org) | arrays | BSD-3-Clause |
| Matplotlib (https://matplotlib.org) | every plot and map; its Qhull (Delaunay triangulation of the prism mesh) | Matplotlib licence (PSF-based); Qhull licence |
| Pillow (https://python-pillow.org) | writing animated GIFs, the screenshot tool | MIT-CMU (HPND) |
| Tkinter / Tcl/Tk (with Python, https://www.tcl-lang.org) | the window | PSF licence; Tcl/Tk BSD-style licence |
| appnope (macOS only) | keeps macOS App Nap off | BSD |

The documentation's pictures are this project's own. The screenshots
(`docs/screenshots/`, made by `tools/screenshots.py`) show SemiSim 3D. Of
the animations of docs/PHYSICS.md (`docs/anim/`), two are drawn with
Matplotlib from the program's own results and three with Manim Community
(https://www.manim.community, MIT licence) from `docs/anim/scenes.py`,
turned into GIFs with FFmpeg (https://ffmpeg.org). Manim, LaTeX and FFmpeg
are only tools for making these pictures: none of them is distributed with
SemiSim 3D or needed to run it. Plot colours: Matplotlib's colour maps
(viridis, plasma, inferno, magma, cividis by S. van der Walt, N. Smith and E.
Firing; CC0), the Okabe-Ito colour-blind-safe palette and the Tableau 10
palette (see docs/SOURCES.md).

## Physics, parameters and device data

The models, parameter values, device structures and test references come
from the publications listed in [docs/SOURCES.md](docs/SOURCES.md). The
program uses facts and numbers from them (equations, measured values) with
their sources named, and no text, figures or tables are copied. Where
sources disagree, a representative value was picked; docs/SOURCES.md says so.

## Names and trademarks

Part numbers, company and product names (in the `RW:` device templates and in
docs/SOURCES.md) only identify the parts and documents meant. They are
trademarks of their owners, who are not connected with SemiSim 3D. The `RW:`
templates follow the class and ratings in the parts' public data sheets;
they are not the real parts' dies.
