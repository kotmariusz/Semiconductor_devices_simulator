"""Manim scenes of docs/PHYSICS.md: how the core discretises and solves.

Schematic animations (no simulator data): the box method, the
Scharfetter-Gummel flux and the extrapolation of stabilized cycles.

Needs Manim Community (pip install manim; it needs LaTeX for the formulas)
and ffmpeg.  make_gifs.py renders a scene and turns it into the GIF the page
shows:

    python3 docs/anim/make_gifs.py box_method sg_flux stabilized_cycles

or by hand: manim -r 960,540 --fps 15 docs/anim/scenes.py ScharfetterGummel,
then make_gifs.py --gif <the .mp4> docs/anim/sg_flux.gif.
"""
import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, UL, UR, DL, ORIGIN, Arrow, Axes, Create, DashedLine, DecimalNumber, Dot, FadeIn,
                   Indicate, LaggedStart, Line, MathTex, Rectangle, Scene, Text, Transform, ValueTracker, VGroup,
                   Write, always_redraw, config, linear, smooth)

BG, PANEL = "#05090f", "#0b1422"
TEXT, SUB = "#dae8fb", "#5a8aaa"
BLUE, GREEN, YELLOW, RED, PURPLE, ORANGE = "#00a8f0", "#00cc80", "#f0c020", "#ff3050", "#b060ff", "#ff7820"
FONT = "DejaVu Sans"
config.background_color = BG


def txt(s, size=24, color=TEXT, **kw):
    return Text(s, font=FONT, font_size=size, color=color, **kw)


def title(scene, s, sub=None):
    t = txt(s, 30, BLUE, weight="BOLD").to_corner(UL, buff=0.35)
    g = VGroup(t)
    if sub:
        g.add(txt(sub, 19, SUB).next_to(t, DOWN, aligned_edge=LEFT, buff=0.12))
    scene.play(FadeIn(g, shift=0.2 * DOWN), run_time=0.8)
    return g


class BoxMethod(Scene):
    """A non-uniform mesh, one node's box, the fluxes through its faces and
    the balance they add up to."""

    def construct(self):
        title(self, "Box method", "every node owns a box; each equation is a balance of fluxes through its faces")
        xs = np.array([0.0, 0.9, 2.3, 4.0, 5.0, 5.8]) - 2.9
        ys = np.array([0.0, 0.8, 2.15, 3.55, 4.3]) - 2.15
        x0, y0 = -3.55, -0.5                             # where the mesh sits on the frame
        P = lambda i, j: np.array([x0 + xs[i], y0 + ys[j], 0.0])
        grid = VGroup(*[Line(P(i, 0), P(i, len(ys) - 1), color=SUB, stroke_width=1.5) for i in range(len(xs))],
                      *[Line(P(0, j), P(len(xs) - 1, j), color=SUB, stroke_width=1.5) for j in range(len(ys))])
        dots = VGroup(*[Dot(P(i, j), radius=0.045, color=SUB) for i in range(len(xs)) for j in range(len(ys))])
        self.play(Create(grid), FadeIn(dots), run_time=1.5)
        cap = txt("a graded mesh: dense where the fields change fast", 20, SUB).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(cap), run_time=0.5)

        i, j = 2, 2
        k = Dot(P(i, j), radius=0.09, color=YELLOW)
        nb = {"E": (i + 1, j), "W": (i - 1, j), "N": (i, j + 1), "S": (i, j - 1)}
        nbd = VGroup(*[Dot(P(*v), radius=0.075, color=BLUE) for v in nb.values()])
        lk = MathTex("k", color=YELLOW, font_size=36).next_to(k, DL, buff=0.06)
        self.play(FadeIn(k, scale=2), Write(lk), FadeIn(nbd), run_time=0.8)

        xm = [(xs[i - 1] + xs[i]) / 2, (xs[i] + xs[i + 1]) / 2]
        ym = [(ys[j - 1] + ys[j]) / 2, (ys[j] + ys[j + 1]) / 2]
        box = Rectangle(width=xm[1] - xm[0], height=ym[1] - ym[0], color=YELLOW, fill_color=YELLOW,
                        fill_opacity=0.12, stroke_width=2.5)
        box.move_to([x0 + sum(xm) / 2, y0 + sum(ym) / 2, 0])
        cap2 = txt("its box: half-way to each neighbour (on a prism mesh: the Voronoi cell)", 20, SUB) \
            .to_edge(DOWN, buff=0.35)
        self.play(Create(box), Transform(cap, cap2), run_time=1.0)

        # one edge and its face, labelled
        hE = Line(P(i, j), P(i + 1, j), color=GREEN, stroke_width=5)
        hl = MathTex("h_{kb}", color=GREEN, font_size=30).move_to(P(i + 1, j) + np.array([-0.45, -0.3, 0]))
        lb = MathTex("b", color=BLUE, font_size=34).next_to(P(i + 1, j), UR, buff=0.06)
        face = Line([x0 + xm[1], y0 + ym[0], 0], [x0 + xm[1], y0 + ym[1], 0], color=ORANGE, stroke_width=6)
        fl = MathTex("A_{kb}", color=ORANGE, font_size=30).next_to(face.get_top(), RIGHT, buff=0.12).shift(0.12 * DOWN)
        self.play(Create(hE), Write(hl), Write(lb), run_time=0.7)
        self.play(Create(face), Write(fl), run_time=0.7)

        arrows = VGroup()
        for name, (a, b) in nb.items():
            c = np.array([x0 + sum(xm) / 2, y0 + sum(ym) / 2, 0])
            o = 0.3                                        # off the mesh lines
            if name == "E":
                s, e = [x0 + xm[1] - 0.3, c[1] + o, 0], [x0 + xm[1] + 0.4, c[1] + o, 0]
            elif name == "W":
                s, e = [x0 + xm[0] + 0.3, c[1] + o, 0], [x0 + xm[0] - 0.4, c[1] + o, 0]
            elif name == "N":
                s, e = [c[0] + o, y0 + ym[1] - 0.3, 0], [c[0] + o, y0 + ym[1] + 0.4, 0]
            else:
                s, e = [c[0] + o, y0 + ym[0] + 0.3, 0], [c[0] + o, y0 + ym[0] - 0.4, 0]
            arrows.add(Arrow(s, e, buff=0, color=RED, stroke_width=5, max_tip_length_to_length_ratio=0.35))
        cap3 = txt("a flux leaves through every face", 20, SUB).to_edge(DOWN, buff=0.35)
        self.play(*[Create(a) for a in arrows], Transform(cap, cap3), run_time=1.0)

        right = 3.7
        eq1 = MathTex(r"\sum_b A_{kb}\,F_{kb}", r"=", r"V_k\,S_k", font_size=40).move_to([right, 1.6, 0])
        eq1[0].set_color(RED); eq1[2].set_color(YELLOW)
        e1a = txt("flux out of the box", 17, RED).next_to(eq1[0], DOWN, buff=0.18)
        e1b = txt("made inside it", 17, YELLOW).next_to(eq1[2], DOWN, buff=0.18)
        self.play(Write(eq1), FadeIn(e1a), FadeIn(e1b), run_time=1.4)
        self.wait(0.6)
        lab_p = txt("Poisson:", 19, BLUE).move_to([right, 0.45, 0])
        eqp = MathTex(r"F_{kb}=-\varepsilon\,\frac{\psi_b-\psi_k}{h_{kb}},\quad S_k=\rho_k", font_size=32) \
            .next_to(lab_p, DOWN, buff=0.15)
        lab_n = txt("electrons:", 19, BLUE).next_to(eqp, DOWN, buff=0.3)
        eqn = MathTex(r"F_{kb}=-J_{n,kb}/q,\quad S_k=G-R-\frac{\partial n}{\partial t}", font_size=32) \
            .next_to(lab_n, DOWN, buff=0.15)
        self.play(FadeIn(lab_p), Write(eqp), run_time=1.2)
        self.play(FadeIn(lab_n), Write(eqn), run_time=1.2)
        cap4 = txt("one equation per node and unknown: charge and particles are conserved exactly, box by box",
                   19, SUB).to_edge(DOWN, buff=0.35)
        self.play(Transform(cap, cap4), Indicate(box, color=YELLOW, scale_factor=1.06), run_time=1.2)
        self.wait(2.0)


class ScharfetterGummel(Scene):
    """The density between two nodes for a growing potential drop: linear
    interpolation against the exponential (Scharfetter-Gummel) profile."""

    def construct(self):
        title(self, "Scharfetter-Gummel flux", "the density along an edge, for a constant field and current")
        D = ValueTracker(0.0)
        na, nb = 0.85, 0.25
        ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 1.1, 0.5], x_length=6.2, y_length=3.6, tips=False,
                  axis_config=dict(color=SUB, stroke_width=2, include_ticks=False)).shift(2.1 * LEFT + 0.55 * DOWN)
        la = MathTex("a", color=BLUE, font_size=34).next_to(ax.c2p(0, 0), DOWN, buff=0.15)
        lb = MathTex("b", color=BLUE, font_size=34).next_to(ax.c2p(1, 0), DOWN, buff=0.15)
        yl = MathTex("n(x)", color=TEXT, font_size=30).next_to(ax.c2p(0, 1.1), LEFT, buff=0.15)
        self.play(Create(ax), Write(la), Write(lb), Write(yl), run_time=1.0)

        def g(u, d):
            return u if abs(d) < 1e-6 else np.expm1(d * u) / np.expm1(d)

        lin = DashedLine(ax.c2p(0, na), ax.c2p(1, nb), color=SUB, stroke_width=3)
        prof = always_redraw(lambda: ax.plot(lambda u: na + (nb - na) * g(u, D.get_value()), x_range=[0, 1, 0.005],
                                             color=GREEN, stroke_width=5))
        da = Dot(ax.c2p(0, na), color=BLUE, radius=0.08); db = Dot(ax.c2p(1, nb), color=BLUE, radius=0.08)
        lna = MathTex("n_a", color=BLUE, font_size=30).next_to(da, LEFT, buff=0.12)
        lnb = MathTex("n_b", color=BLUE, font_size=30).next_to(db, RIGHT, buff=0.12)
        self.play(FadeIn(da), FadeIn(db), Write(lna), Write(lnb), Create(lin), run_time=0.8)
        self.play(Create(prof), run_time=0.6)
        leg = VGroup(VGroup(DashedLine(ORIGIN, 0.5 * RIGHT, color=SUB), txt("linear interpolation", 17, SUB))
                     .arrange(RIGHT, buff=0.15),
                     VGroup(Line(ORIGIN, 0.5 * RIGHT, color=GREEN, stroke_width=5), txt("exact (Scharfetter-Gummel)",
                                                                                        17, GREEN))
                     .arrange(RIGHT, buff=0.15)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        leg.next_to(ax, UP, buff=0.12).align_to(ax, LEFT).shift(0.3 * RIGHT)
        self.play(FadeIn(leg), run_time=0.5)

        # potential along the edge: a small inset
        ax2 = Axes(x_range=[0, 1, 1], y_range=[-1, 1, 1], x_length=2.2, y_length=1.3, tips=False,
                   axis_config=dict(color=SUB, stroke_width=1.5, include_ticks=False)).move_to([4.6, 1.55, 0])
        ax2.x_axis.set_opacity(0.0)
        frame2 = Rectangle(width=2.4, height=1.5, color=SUB, stroke_width=1.5).move_to(ax2)
        pl = always_redraw(lambda: ax2.plot(lambda u: np.clip(D.get_value() / 8.0, -1, 1) * (u - 0.5) * 1.8,
                                            x_range=[0, 1, 0.5], color=PURPLE, stroke_width=4))
        psi = MathTex(r"\psi(x)", color=PURPLE, font_size=28).next_to(ax2, UP, buff=0.08)
        dlab = MathTex(r"\Delta=\frac{\psi_b-\psi_a}{V_T}=", font_size=32).next_to(ax2, DOWN, buff=0.3).shift(0.35 * LEFT)
        dval = always_redraw(lambda: DecimalNumber(D.get_value(), num_decimal_places=1, include_sign=True,
                                                   font_size=32, color=YELLOW).next_to(dlab, RIGHT, buff=0.12))
        self.play(Create(frame2), Write(psi), Create(pl), Write(dlab), FadeIn(dval), run_time=1.0)

        eq = MathTex(r"J_n=\frac{q\,\mu_n V_T}{h}\Big[\,n_b\,B(\Delta)-n_a\,B(-\Delta)\,\Big]", font_size=31) \
            .move_to([4.25, -0.75, 0])
        eqb = MathTex(r"B(x)=\frac{x}{e^{x}-1}", font_size=30, color=SUB).next_to(eq, DOWN, buff=0.22)
        self.play(Write(eq), FadeIn(eqb), run_time=1.2)

        def B(x):
            return 1.0 if abs(x) < 1e-9 else x / np.expm1(x)
        def weights():
            g1 = VGroup(MathTex(r"B(\Delta)=", font_size=28, color=BLUE),
                        DecimalNumber(B(D.get_value()), num_decimal_places=2, font_size=28, color=BLUE)) \
                .arrange(RIGHT, buff=0.1)
            g2 = VGroup(MathTex(r"B(-\Delta)=", font_size=28, color=BLUE),
                        DecimalNumber(B(-D.get_value()), num_decimal_places=2, font_size=28, color=BLUE)) \
                .arrange(RIGHT, buff=0.1)
            return VGroup(g1, g2).arrange(RIGHT, buff=0.6).next_to(eqb, DOWN, buff=0.28)
        wb = always_redraw(weights)
        self.play(FadeIn(wb), run_time=0.4)

        cap = txt("no field: pure diffusion, the profile is the straight line", 20, SUB).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(cap), run_time=0.4)
        self.wait(0.6)
        cap2 = txt("a strong field: the density of the upwind node is carried along, no overshoot on any mesh",
                   20, SUB).to_edge(DOWN, buff=0.3)
        self.play(D.animate.set_value(7.0), Transform(cap, cap2), run_time=3.0, rate_func=smooth)
        self.wait(0.8)
        self.play(D.animate.set_value(-7.0), run_time=3.5, rate_func=smooth)
        self.wait(0.8)
        cap3 = txt("densities over 40 decades stay positive: the flux is exact for exponential profiles",
                   20, SUB).to_edge(DOWN, buff=0.3)
        self.play(D.animate.set_value(0.0), Transform(cap, cap3), run_time=2.5, rate_func=smooth)
        self.wait(1.8)


class StabilizedCycles(Scene):
    """Cycle-end values approaching a periodic state geometrically, and the
    Aitken jump to their limit (schematic numbers)."""

    def construct(self):
        title(self, "Stabilized cycles", "the load capacitor's voltage at the end of each cycle (schematic, ratio 0.93)")
        rho, Vs = 0.93, 1.0
        ax = Axes(x_range=[0, 40, 10], y_range=[0, 1.1, 0.5], x_length=8.6, y_length=3.7, tips=False,
                  axis_config=dict(color=SUB, stroke_width=2, font_size=24),
                  x_axis_config=dict(numbers_to_include=[10, 20, 30, 40]),
                  y_axis_config=dict(include_ticks=False)).shift(0.75 * DOWN + 1.0 * LEFT)
        xl = txt("cycle", 18, SUB).next_to(ax.c2p(40, 0), RIGHT, buff=0.25)
        yl = MathTex(r"V_k", font_size=32).next_to(ax.c2p(0, 1.1), LEFT, buff=0.15)
        lim = DashedLine(ax.c2p(0, Vs), ax.c2p(40, Vs), color=SUB, stroke_width=2)
        ll = txt("periodic state", 16, SUB).next_to(lim, RIGHT, buff=0.1)
        self.play(Create(ax), FadeIn(xl), Write(yl), Create(lim), FadeIn(ll), run_time=1.0)

        V = [Vs * (1 - rho ** k) for k in range(41)]
        plain = VGroup(*[Dot(ax.c2p(k, V[k]), radius=0.055, color="#8fb3cf") for k in range(1, 41)])
        cap = txt("plain cycling: each cycle closes only 7 % of the remaining gap", 20, SUB).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(cap), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(d) for d in plain], lag_ratio=0.25, run_time=3.0, rate_func=linear))
        self.wait(0.4)
        self.play(plain.animate.set_opacity(0.35), run_time=0.4)

        acc = VGroup(*[Dot(ax.c2p(k, V[k]), radius=0.075, color=GREEN) for k in range(1, 5)])
        cap2 = txt("with extrapolation: four cycle ends whose changes shrink at a steady ratio...", 20, SUB) \
            .to_edge(DOWN, buff=0.3)
        self.play(Transform(cap, cap2), LaggedStart(*[FadeIn(d, scale=1.6) for d in acc], lag_ratio=0.5, run_time=1.6))
        eq = MathTex(r"V_\infty \approx V_k-\frac{(V_k-V_{k-1})^2}{V_k-2V_{k-1}+V_{k-2}}", font_size=34) \
            .move_to([3.6, 2.15, 0])
        self.play(Write(eq), run_time=1.2)
        a2 = V[4] - (V[4] - V[3]) ** 2 / (V[4] - 2 * V[3] + V[2])
        jump = Arrow(ax.c2p(4, V[4]), ax.c2p(5, a2), buff=0.06, color=YELLOW, stroke_width=5,
                     max_tip_length_to_length_ratio=0.12)
        cap3 = txt("...jump to their limit (Aitken's delta-squared)", 20, SUB).to_edge(DOWN, buff=0.3)
        self.play(Transform(cap, cap3), Create(jump), run_time=1.0)
        after = VGroup(*[Dot(ax.c2p(k, Vs - (Vs - a2) * 0.5 ** (k - 5)), radius=0.075, color=GREEN)
                         for k in range(5, 10)])
        cap4 = txt("the next cycles verify it: done when a whole cycle repeats the one before", 20, SUB) \
            .to_edge(DOWN, buff=0.3)
        self.play(Transform(cap, cap4), LaggedStart(*[FadeIn(d, scale=1.6) for d in after], lag_ratio=0.5,
                                                    run_time=1.8))
        n1 = txt("9 cycles", 20, GREEN).next_to(ax.c2p(9, Vs), UP, buff=0.35)
        n2 = txt("plain: still 5 % short after 40", 18, SUB).next_to(ax.c2p(30, V[30]), DOWN, buff=0.45)
        self.play(FadeIn(n1), FadeIn(n2), Indicate(after[-1], color=GREEN), run_time=1.0)
        self.wait(2.2)
