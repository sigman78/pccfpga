"""The steps that shaders and kernels share: from a checked tree to a program."""

from lang.check import Checker
from lang.emit import Places, emit
from lang.ir import Block, Graph, Set, walk
from lang.passes import expand_choices, find_varying, optimize, prepare, use_halves
from shader.toy import STAGE
from sim.asm import Program
from tools.trace.cost import load_costs


def finish(program: Block, graph: Graph, checker: Checker, fast: bool) -> None:
    """Without `fast`, the tree stays what the source says, step by step."""
    prepare(program, graph, fast)
    for block in checker.spare:
        find_varying(block)
    if fast:
        optimize(program)
    # Whether a value is uniform is known only now. A PHI that nothing reads does not count.
    read = {id(p) for i in walk(program) if isinstance(i, Set) for p, _ in i.moves}
    for promise in checker.promises:
        v = promise.value
        if v.varying and (v.op != "PHI" or id(v) in read):
            raise promise.error
    if fast:
        use_halves(program, graph)


COSTS = "four_lanes"  # the profile of spec/costs.yaml for the board, which has 4 lanes


def make(tree: Block, costs: str) -> tuple[Program, Places]:
    """`costs` names a profile of spec/costs.yaml. Only the order of instructions depends on it."""
    expand_choices(tree)
    program, places = emit(tree, load_costs()[costs])
    program.check(STAGE)  # an independent check of the compiler
    return program, places
