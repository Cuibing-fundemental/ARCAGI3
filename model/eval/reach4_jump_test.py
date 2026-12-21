"""Reference tests for the exact query order and the stopping assumptions."""
import unittest
from itertools import product
from reach4_jump import Search


def observed(status):
    s=Search(len(status))
    received=[]
    while s.k:
        k=s.k
        assert k not in received
        received.append(k)
        s.record(status[k-1])
    return s.best,received


def independent(status):
    m=len(status)
    q=[1]
    if not status[0]:return 0,q
    b=1
    while b<m:
        t=min(b+5,m)
        q.append(t)
        if status[t-1]:b=t
        else:
            for x in range(b+1,t):
                q.append(x)
                if not status[x-1]:return x-1,q
                b=x
            return b,q
    return b,q


class Order(unittest.TestCase):
    def test_first(self):
        self.assertEqual(observed([0,1,1,1,1,1,1]),(0,[1]))
        self.assertEqual(observed([1,0,1,1,1,0]),(1,[1,6,2]))
        self.assertEqual(observed([1,1,0,1,1,0,1,1]),(2,[1,6,2,3]))

    def test_clamp(self):
        self.assertEqual(observed([1]),(1,[1]))
        self.assertEqual(observed([1,1,1,1,1]),(5,[1,5]))
        self.assertEqual(observed([1,1,1,1,0]),(4,[1,5,2,3,4]))
        self.assertEqual(observed([1]*6+[0]),(6,[1,6,7]))
        self.assertEqual(observed([1]*11+[1,0,1,1,0]),(12,[1,6,11,16,12,13]))

    def test_implied(self):
        self.assertEqual(observed([1,0,0,0,0,1]),(6,[1,6]))

    def test_all_monotonic_game_lengths(self):
        for m in range(1,226):
            for k in range(0,m+1):
                items=[1]*k+[0]*(m-k)
                actual=observed(items)
                self.assertEqual(actual,independent(items))
                self.assertEqual(actual[0],k)

    def test_arbitrary_nonmonotonic(self):
        for length in range(1,15):
            for decisions in product((0,1),repeat=length):
                self.assertEqual(observed(decisions),independent(decisions))


if __name__=="__main__":unittest.main()
