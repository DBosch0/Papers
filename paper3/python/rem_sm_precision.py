"""Independent small-q check at the printed Paper III thresholds.

Evaluate the symmetric active face C=0, U+W=s and the one-point endpoint
r=s. With equal standardized thresholds, integrate the bivariate normal
density in correlation from zero. Check the inward slopes. This verifies
a local branch only, without claiming global minimisation.
"""
import mpmath as m


def check(alpha, tr, x):
    al, tr, x = map(m.mpf, (alpha, tr, x))
    s = x*x
    q = m.mpf('0.002')
    a, d = (1+q)/2, (1-q)/2
    theta = al*tr
    phi = m.npdf
    Phi = m.ncdf
    t = (theta-al*s)/m.sqrt(al*s)
    b = m.findroot(lambda b: b-phi(t-b)/Phi(t-b), m.mpf('.15'))

    def first(v):
        z = (theta-al*v)/m.sqrt(al*v)-b
        return al*(v-1-m.log(v))/2-b*b/2-m.log(Phi(z))

    def block(r, u, v, l):
        z = (theta-al*u/r)/m.sqrt(al*v)-(1+l[0])*l[1]
        rho, tilt = l
        density = lambda h: m.exp(-z*z/(1+h))/(2*m.pi*m.sqrt(1-h*h))
        prob = Phi(z)**2+m.quad(density, [0, rho])
        return -(1+rho)*tilt**2-m.log(prob)

    def second(u, la, ld, v=s):
        w = v-u
        rho = (u-w)/v
        return (al*(u/a+w/d-2-m.log(u*w/(a*d)))/2
                + a*block(a, u, v, (rho, la)) + d*block(d, w, v, (-rho, ld)))

    def eq(u, la, ld):
        return tuple(m.diff(second, (u, la, ld), order)
                     for order in [(1,0,0), (0,1,0), (0,0,1)])

    opt = m.findroot(eq, (s*a, b, b))
    assert 0 < opt[0] < s and m.diff(first, s) < 0
    assert m.diff(lambda v: second(*opt, v), s) < 0
    assert m.diff(lambda u: second(u, opt[1], opt[2]), opt[0], 2) > 0
    e = a*m.log(2*a)+d*m.log(2*d)+second(*opt)-2*first(s)
    print('dps', m.mp.dps, 'alpha', alpha, 'x', x, 'q', q, 'E2', m.nstr(e, 17),
          'U', m.nstr(opt[0], 16), 'max residual', m.nstr(max(map(abs, eq(*opt))), 3), flush=True)


if __name__ == '__main__':
    for m.mp.dps in (32, 48):
        check(2, '.845', '.49921')
        check(4, '.86', '.64578')
