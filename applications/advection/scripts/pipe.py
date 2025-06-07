import sympy as sym
import math


def main():
    if False:
        x = sym.Symbol('x')
        y = sym.Symbol('y')
        t = sym.Symbol('t')

        x0 = sym.Symbol('x0')
        y0 = sym.Symbol('y0')

        r = sym.sqrt(x * x + y * y)
        d = sym.atan(y/x)
    else:
        d = sym.Symbol('d')
        r = sym.Symbol('r')
        t = sym.Symbol('t')
        c2 = sym.Symbol('c2')

        x0 = sym.Symbol('x0')
        y0 = sym.Symbol('y0')


    d1 = d - t
    x1 = sym.sin(d1) * r
    y1 = sym.cos(d1) * r

    distance2 = (x1-x0)**2+(y1-y0)**2
    temp = sym.exp(-distance2 / 2 / c2)

    print(temp)

    print(temp.diff(t))

if __name__ == '__main__':
    main()
