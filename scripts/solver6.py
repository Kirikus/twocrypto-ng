W = 10**18
MASK = (1 << 256) - 1


def check(v):
    if v < 0 or v > MASK:
        raise OverflowError
    return v


def solve(row, d):
    # Rows have passed Opt5 input validation.
    if d is None:
        return None
    a, g, x, y, _ = row
    if x < y:
        x, y = y, x
    s = x + y

    try:
        for i in range(255):
            if not d:
                return None
            k = check((4 * W * x // d) * y) // d
            h = (abs(g + W - k) + 1) & MASK
            m = check(check(check(check(W * d) // g * h) // g * h) * 10000) // a
            n = check(4 * W * k) // h if h else 0
            f = check(
                check(check(s + check(s * n) // W) + check(2 * m) // k)
                - check(n * d) // W
            )
            plus = check(d * check(f + s)) // f
            minus = check(d * d) // f
            correction = check(check(d * (m // f)) // W * abs(W - k)) // k
            minus = check(minus + correction if W > k else minus - correction)
            prev = d
            d = plus - minus if plus > minus else (minus - plus) // 2
            if check(abs(d - prev) * 10**14) < max(10**16, d):
                for z in (x, y):
                    if not 5 * 10**15 <= z * W // d <= 5 * 10**19:
                        return None
                return d, i + 1
    except ArithmeticError:
        return None
    return None
