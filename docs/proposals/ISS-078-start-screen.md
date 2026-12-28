# Proposal: Version and progress on the start screen

Issue: ISS-078.
Status: proposed on 2026-12-28 at the wish of the user. Not started.

## What it would show

Until the first image, the display shows only the logo (DEC-134). Below it there would be two more things:

```
                    (logo)

        LOADING FILM   [########......]  57%

 *                                 V0.3 F9E85D2 80/100 MHZ
```

- **Version, small, in the lower right corner:** the version, the commit of the bitstream, and the clocks of the core and of the
  memory. A `+` behind the commit means that the source had changes that were not committed. One look then says which bitstream
  is loaded.
- **Progress, below the logo:** what the PC is loading, and how much of it is there. It is most useful for a film: 7 MB
  take about 24 seconds at 300 KB/s.
- **A dot in the lower left corner** that lights while bytes arrive. It needs no help from the PC, so it also works with old
  tools and shows that the cable works.

If nothing is loading, the line below the logo says `READY`.

## The question behind it

The board cannot know how much is still to come. A write command carries its own length, but the tools send a large
file in many commands. So a bar made by the hardware alone would fill and start again all the time. The PC has to say
how far it is.

| Way | What it can show | Cost | |
| :--- | :--- | :--- | :--- |
| Hardware only | The dot | A few flip-flops | Part of the proposal |
| One register with the progress | A bar, but no words | A register, a bar in the display, and a second way for the version | |
| **Two lines of text that the PC can write** | A bar, words and errors | One EBR of 208, 114 are used | **Proposed** |

## Proposed design

One block RAM holds the font and the two lines of text. It has two ports with a clock each: the host writes, and the display
reads. So nothing else has to cross between the clocks. The bar consists of characters, full blocks and parts of a block, so
the hardware does not know that there is a bar.

- **Room:** 128 characters of 8 x 8 dots are 1,024 bytes, and two lines of 80 are 160. One EBR has 2,048 bytes.
- **Time:** a character covers at least 8 pixels, and needs two reads, the letter and then its dots.
- **Address:** a place of its own in `host_port`, such as 12. Today 0, 13, 14 and 15 are used.
- **The logo stays as it is.** Its name is one table in `rtl/shader/logo.sv`. A new name of the project changes this table and
  nothing here, if no text repeats the name.

**The version should not change the placement.** If it were part of the source, each commit could give another netlist, and so
another clock. `ecpbram` can change the content of a block RAM after placing. `tools/bitstream.py` would write the version in
this way, between nextpnr and `ecppack`. This was not tried yet.

**The PC** reports from `Board.write`, a few times a second. A line is 87 bytes on the wire, about 0.3 ms.

## Later, with the same lines

- `FAULT` with its cause and the place in the program, in place of a black or frozen image.
- `MEMORY FAILED`, if the SDRAM does not start.
- The version as a register as well, so that the tools can warn about an old bitstream.

## Steps

1. The text in the display, with a bench like `tb/logo_tb.sv`, and a picture for the user to look at.
2. The version through `ecpbram`.
3. The progress from the tools, first for the film.
4. Placements, and a look at the board.

## Open questions

- **Loading a second program:** the start screen is gone after the first image, and comes back only when the bitstream is loaded
  or the whole chip is reset. The reset of the tools (`Control.RESET`) keeps the last image. So the progress of a second program
  needs a bit with which the PC brings the start screen back. The last image would then disappear at once.
- **What the version counts:** the repo has no version numbers yet. The commit alone would be enough to start.
- The cost in LUTs is not known. The clock of the pixels has much room, and the core is not touched.
