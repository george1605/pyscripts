# Implementing the math behind RSA

def pick_two_primes():
    # Default primes for demonstration
    return 61, 53

def find_primes(start, end):
    primes = []
    for num in range(start, end + 1):
        if num > 1:
            for i in range(2, int(num**0.5) + 1):
                if (num % i) == 0:
                    break
            else:
                primes.append(num)
    return primes

def gcd(a, b):
    while b:
        a, b = b, a % b
    return a

def compute_e(t):
    # gcd(e, t) = 1 and must be smaller than t
    e = 3
    while gcd(e, t) != 1:
        e += 2
    return e

use_default = False
p, q = pick_two_primes()
N = p * q
t = (p - 1) * (q - 1)
e = 65537 if use_default else compute_e(t)  # Usual choice but can compute another
l = t / gcd(p - 1, q - 1)  # Totient function

d = pow(e, -1, int(l))

pub_key = (e, N)
priv_key = (d, N)

print("Public Key:", pub_key)
print("Private Key:", priv_key)