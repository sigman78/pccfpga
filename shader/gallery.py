"""The shaders. `just shader --list` shows them."""

from shader.toy import Shader, Toy, Uniform
from sim.asm import C, Reg


def gradient(t: Toy) -> Reg:
    """Integers only: red follows x, green y, and blue the number of the image."""
    with t.setup():
        rest, blue = t.sreg("u32"), t.sreg("u32")
        t.MUL.u32(rest, t.row, t.bits((255 << 16) // (t.height - 1)))
        t.SHR.u32(rest, rest, C.c_sixteen)
        t.SHL.u32(rest, rest, C.c_eight)
        t.SHL.u32(blue, t.uniform(Uniform.FRAME), C.c_sixteen)
        t.AND.u32(blue, blue, t.bits(0xFF0000))
        t.OR.u32(rest, rest, blue)
        t.OR.u32(rest, rest, t.bits(0xFF000000))
    red, column = t.vreg("i32"), t.column()
    t.MUL.i32(red, column, t.bits((255 << 16) // (t.width - 1), "i32"))
    t.SHR.u32(red, red, C.c_sixteen)
    t.OR.u32(red, red, rest)
    return red


def plasma(t: Toy) -> Reg:
    """Three moving waves are added: along x, along y and around the middle."""
    scale = 8  # or the squares in the middle would count as 0
    with t.setup():
        along_y = t.sreg("f16")
        t.FMA.f16(along_y, t.y, t.number(1.25), t.phase(0.11))
        t.SFU.f16.sin(along_y, along_y)
        y_square = t.sreg("f16")
        t.FMA.f16(y_square, t.y, t.number(scale), C.sr_zero)
        t.FMA.f16(y_square, y_square, y_square, C.sr_zero)
    x, square = t.x(scale), t.vreg("f16")
    t.FMA.f16(square, x, x, y_square)
    distance = t.length(square)
    wave, angle = t.vreg("f16"), t.vreg("f16")
    t.FMA.f16(angle, x, t.number(1.5 / scale), t.phase(0.17))
    t.SFU.f16.sin(wave, angle)
    t.FMA.f16(angle, distance, t.number(-3.0 / scale), t.phase(0.31))
    t.SFU.f16.sin(angle, angle)
    t.ADD.f16(wave, wave, along_y)
    t.ADD.f16(wave, wave, angle)
    t.FMA.f16(wave, wave, t.number(0.25), t.phase(0.05))
    return t.rainbow(wave)


def blobs(t: Toy) -> Reg:
    """Three moving charges. The color follows the sum of 1 / distance squared."""
    x, total = t.x(), t.vreg("f16")
    across, square = t.vreg("f16"), t.vreg("f16")
    t.MOVI(total, 0)
    for speed_x, speed_y, turn in ((0.11, 0.17, 0.0), (0.13, 0.07, 0.3), (0.05, 0.19, 0.6)):
        with t.setup():
            down = t.sreg("f16")
            t.SUB.f16(down, t.y, t.wave(speed_y, 0.35, turn=turn))
            t.FMA.f16(down, down, down, t.number(0.004))  # never 0
        t.SUB.f16(across, x, t.wave(speed_x, 0.55, turn=turn + 0.25))
        t.FMA.f16(square, across, across, down)
        t.SFU.f16.rcp(square, square)
        t.ADD.f16(total, total, square)
    # 1 / total grows slowly near the charges and fast far away from them.
    t.SFU.f16.rcp(total, total)
    t.FMA.f16(total, total, t.number(6.0), t.phase(0.1))
    return t.rainbow(total, (0.5, 0.6, 0.75))


JULIA_BITS = 5
JULIA_STEPS = 1 << JULIA_BITS


def julia(t: Toy) -> Reg:
    """z = z * z + c in q8.24, with a c that moves on a circle. Lanes leave when |z| > 2."""
    step = round(3.0 / t.height * (1 << 24))
    with t.setup():
        real, imaginary, zy_start = (t.sreg("q8_24") for _ in range(3))
        t.CVT.q8_24.f16(real, t.wave(0.03, 0.7885, turn=0.25))
        t.CVT.q8_24.f16(imaginary, t.wave(0.03, 0.7885))
        up = t.bits(-step, "q8_24")
        t.FMA.q8_24(zy_start, t.row, up, t.bits(step * (t.height - 1) // 2, "q8_24"), 0)
        four, turns = t.bits(4 << 24, "q8_24"), t.sreg("u32")
    column, count = t.column(), t.vreg("u32")
    zx, zy, xx, yy, size = (t.vreg("q8_24") for _ in range(5))
    left = t.bits(-step * (t.width - 1) // 2, "q8_24")
    t.FMA.q8_24(zx, column, t.bits(step, "q8_24"), left, 0)
    t.ADD.q8_24(zy, zy_start, C.sr_zero)
    t.MOVI(count, 0)
    t.MOVI(turns, JULIA_STEPS)
    everyone, scratch, inside = t.sreg("u32"), t.sreg("u32"), t.preg()
    t.ADD.u32(everyone, C.sr_exec, C.sr_zero)
    t.label("iterate")
    t.FMA.q8_24.rnd(xx, zx, zx, C.sr_zero, 24)
    t.FMA.q8_24.rnd(yy, zy, zy, C.sr_zero, 24)
    t.ADD.q8_24(size, xx, yy)
    t.CMP.q8_24.le(inside, size, four)
    t.SAVEXEC(scratch, inside, "escaped")
    t.ADD.q8_24(zx, zx, zx)
    t.FMA.q8_24.rnd(zy, zx, zy, imaginary, 24)
    t.SUB.q8_24(zx, xx, yy)
    t.ADD.q8_24(zx, zx, real)
    t.ADD.u32(count, count, C.c_one)
    t.SUB.u32(turns, turns, C.c_one)
    t.BRA.nz(turns, "iterate")
    t.label("escaped")
    t.SETEXEC(everyone)
    level = t.vreg("f16")
    t.CVT.f16.u32(level, count)
    t.FMA.f16(level, level, t.number(1 / JULIA_STEPS), t.number(0.5))
    return t.rainbow(level, (0.0, 0.08, 0.2))


BALL_Z = 3.0
LIGHT = (-0.48, 0.74, -0.47)


def ball(t: Toy) -> Reg:
    """A mirror ball jumps on a floor of squares, with its shadow. Every ray is solved exactly.

    The camera is at the origin and looks along z. The ball has radius 1, and the floor is at
    y = -1. A ray that hits the ball goes on as its reflection, so all rays end at the floor or in
    the sky.
    """
    one, zero = t.number(1.0), C.sr_zero
    light_x, light_y, light_z = (t.number(value) for value in LIGHT)
    with t.setup():
        ball_x, ball_z = t.wave(0.13, 1.1), t.number(BALL_Z)
        jump, ball_y, rest, middle, square_y = (t.sreg("f16") for _ in range(5))
        t.MAX.f16(jump, t.wave(0.41, 0.9), t.wave(0.41, 0.9, turn=0.5))  # |sin|
        t.ADD.f16(ball_y, jump, zero)
        # 1 - |center|^2, and what the row adds to the products
        t.FMA.f16(rest, ball_x, ball_x, t.number(BALL_Z**2 - 1))
        t.FMA.f16(rest, ball_y, ball_y, rest)
        t.SUB.f16(rest, zero, rest)
        t.FMA.f16(middle, t.y, ball_y, ball_z)
        t.FMA.f16(square_y, t.y, t.y, one)

    # The ray is (x, y, 1). Find s with |s * ray - center| = 1.
    x = t.x()
    square, along, root, inverse, s = (t.vreg("f16") for _ in range(5))
    t.FMA.f16(square, x, x, square_y)
    t.FMA.f16(along, x, ball_x, middle)
    t.FMA.f16(root, along, along, zero)
    t.FMA.f16(root, square, rest, root)
    hit = t.preg()
    t.CMP.f16.gt(hit, root, zero)

    from_x, from_y, from_z, to_x, to_y, to_z = (t.vreg("f16") for _ in range(6))
    shade = t.vreg("f16")
    for reg in (from_x, from_y, from_z, shade):
        t.MOVI(reg, 0)
    t.ADD.f16(to_x, x, zero)
    t.ADD.f16(to_y, t.y, zero)
    t.ADD.f16(to_z, one, zero)
    with t.warp_if(hit):
        t.SFU.f16.rsq(inverse, root)
        t.FMA.f16(root, root, inverse, zero)
        t.SFU.f16.rcp(inverse, square)
        t.SUB.f16(s, along, root)
        t.FMA.f16(s, s, inverse, zero)
        t.FMA.f16(from_x, x, s, zero)
        t.FMA.f16(from_y, t.y, s, zero)
        t.ADD.f16(from_z, s, zero)
        normal_x, normal_y, normal_z = (t.vreg("f16") for _ in range(3))
        t.SUB.f16(normal_x, from_x, ball_x)
        t.SUB.f16(normal_y, from_y, ball_y)
        t.SUB.f16(normal_z, from_z, ball_z)
        # The reflection is ray - 2 * (ray . normal) * normal.
        t.FMA.f16(s, x, normal_x, normal_z)
        t.FMA.f16(s, t.y, normal_y, s)
        t.FMA.f16(s, s, t.number(-2.0), zero)
        t.FMA.f16(to_x, s, normal_x, to_x)
        t.FMA.f16(to_y, s, normal_y, to_y)
        t.FMA.f16(to_z, s, normal_z, to_z)
        t.FMA.f16(shade, normal_x, light_x, zero)
        t.FMA.f16(shade, normal_y, light_y, shade)
        t.FMA.f16(shade, normal_z, light_z, shade)
        t.MAX.f16(shade, shade, zero)
        t.free(normal_x, normal_y, normal_z)

    # The sky is brighter at the horizon.
    red, green, blue = x, square, root
    t.MAX.f16(s, to_y, zero)
    t.FMA.f16(red, s, t.number(-220.0), t.number(170.0))
    t.FMA.f16(green, s, t.number(-160.0), t.number(200.0))
    t.FMA.f16(blue, s, t.number(-40.0), t.number(240.0))
    down = t.preg()
    t.CMP.f16.lt(down, to_y, t.number(-0.03))
    with t.warp_if(down):
        t.SFU.f16.rcp(inverse, to_y)
        t.SUB.f16(s, t.number(-1.0), from_y)
        t.FMA.f16(s, s, inverse, zero)
        t.FMA.f16(from_x, to_x, s, from_x)
        t.FMA.f16(from_z, to_z, s, from_z)
        column, row = t.vreg("i32"), t.vreg("i32")
        t.CVT.i32.f16(column, from_x)
        t.CVT.i32.f16(row, from_z)
        t.XOR.u32(column, column, row)
        t.AND.u32(column, column, C.c_one)
        t.CVT.f16.i32(along, column)
        t.FMA.f16(along, along, t.number(0.55), t.number(0.4))
        # Shadow: does the way to the light come closer than 1 to the center of the ball?
        t.SUB.f16(from_x, ball_x, from_x)
        t.SUB.f16(from_z, ball_z, from_z)
        rise = t.vreg("f16")
        t.ADD.f16(rise, ball_y, one)
        t.FMA.f16(s, from_x, light_x, zero)
        t.FMA.f16(s, rise, light_y, s)
        t.FMA.f16(s, from_z, light_z, s)
        t.FMA.f16(inverse, from_x, from_x, zero)
        t.FMA.f16(inverse, rise, rise, inverse)
        t.FMA.f16(inverse, from_z, from_z, inverse)
        t.FMA.f16(s, s, s, zero)
        t.SUB.f16(inverse, inverse, s)
        dark = t.preg()
        t.CMP.f16.lt(dark, inverse, one)
        t.FMA.f16(along, along, t.number(0.35), zero, guard=dark)
        t.FMA.f16(red, along, t.number(230.0), zero)
        t.FMA.f16(green, along, t.number(200.0), zero)
        t.FMA.f16(blue, along, t.number(150.0), zero)
        t.free(column, row, rise, dark)
    # The ball itself: a little darker than what it mirrors, with a light spot.
    with t.warp_if(hit):
        t.FMA.f16(s, shade, shade, zero)
        t.FMA.f16(s, s, s, zero)
        t.FMA.f16(s, s, s, zero)
        for channel, tint in ((red, 25.0), (green, 10.0), (blue, 35.0)):
            t.FMA.f16(channel, channel, t.number(0.7), t.number(tint))
            t.FMA.f16(channel, s, t.number(130.0), channel)
    return t.levels(red, green, blue)


LATTICE_STEPS = 20


def lattice(t: Toy) -> Reg:
    """Flies through an endless lattice of balls, one step at a time along each ray.

    Positions are q16.16, so the pattern can repeat every 2 units by cutting off bits.
    """
    with t.setup():
        turn_x, turn_y = t.wave(0.04, 0.35), t.wave(0.06, 0.25)
        way_y = t.sreg("f16")
        t.ADD.f16(way_y, t.y, turn_y)
        square_y, forward = t.sreg("f16"), t.sreg("q16_16")
        t.FMA.f16(square_y, way_y, way_y, t.number(0.8))
        t.SHR.u32(forward, t.uniform(Uniform.TIME), C.c_one)
        one, mask = t.bits(1 << 16, "q16_16"), t.bits((2 << 16) - 1)
        turns = t.sreg("u32")
    x, inverse = t.x(), t.vreg("f16")
    t.ADD.f16(x, x, turn_x)
    t.FMA.f16(inverse, x, x, square_y)
    t.SFU.f16.rsq(inverse, inverse)
    ways = [t.vreg("q16_16") for _ in range(3)]
    way = t.vreg("f16")
    for fixed, part in zip(ways, (x, way_y, t.number(0.8**0.5)), strict=True):
        t.FMA.f16(way, part, inverse, C.sr_zero)
        t.CVT.q16_16.f16(fixed, way)
    travelled, gap, count = t.vreg("q16_16"), t.vreg("f16"), t.vreg("u32")
    t.MOVI(travelled, 0)
    t.MOVI(count, 0)
    t.MOVI(turns, LATTICE_STEPS)
    everyone, scratch, going = t.sreg("u32"), t.sreg("u32"), t.preg()
    at, total, advance = t.vreg("q16_16"), t.vreg("f16"), t.vreg("q16_16")
    t.ADD.u32(everyone, C.sr_exec, C.sr_zero)
    t.label("march")
    t.MOVI(total, 0)
    for fixed, start in zip(ways, (C.sr_zero, C.sr_zero, forward), strict=True):
        t.FMA.q16_16(at, fixed, travelled, start, 16)
        t.AND.u32(at, at, mask)
        t.SUB.q16_16(at, at, one)
        t.CVT.f16.q16_16(gap, at)
        t.FMA.f16(total, gap, gap, total)
    t.SFU.f16.rsq(gap, total)
    t.FMA.f16(gap, total, gap, t.number(-0.45))
    t.CMP.f16.gt(going, gap, t.number(0.02))
    t.SAVEXEC(scratch, going, "arrived")
    t.CVT.q16_16.f16(advance, gap)
    t.ADD.q16_16(travelled, travelled, advance)
    t.ADD.u32(count, count, C.c_one)
    t.SUB.u32(turns, turns, C.c_one)
    t.BRA.nz(turns, "march")
    t.label("arrived")
    t.SETEXEC(everyone)
    # Darker with the distance and with the number of steps
    light, steps = t.vreg("f16"), t.vreg("f16")
    t.CVT.f16.q16_16(light, travelled)
    t.FMA.f16(light, light, light, t.number(6.0))
    t.SFU.f16.rcp(light, light)
    t.CVT.f16.u32(steps, count)
    t.FMA.f16(steps, steps, t.number(-1 / 24), t.number(1.05))
    t.FMA.f16(light, light, steps, C.sr_zero)
    red, green, blue = x, inverse, way
    t.FMA.f16(red, light, t.number(1500.0), C.sr_zero)
    t.FMA.f16(green, light, t.number(1050.0), t.number(8.0))
    t.FMA.f16(blue, light, t.number(700.0), t.number(24.0))
    return t.levels(red, green, blue)


SHADERS = {
    "gradient": Shader("Red follows x, green follows y and blue the time.", gradient),
    "plasma": Shader("A colorful pattern of three moving waves.", plasma),
    "blobs": Shader("Three moving charges and the field around them.", blobs),
    "julia": Shader("A fractal that changes its shape. Lanes stop at different times.", julia),
    "ball": Shader("A mirror ball jumps on a floor of squares.", ball),
    "lattice": Shader("A flight through an endless lattice of balls.", lattice),
}
