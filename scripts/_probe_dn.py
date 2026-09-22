import numpy as np, sys
sys.path.insert(0, r"D:\DigitalFly\src")
from brain import Brain
import collections
b = Brain(seed=0)
fb = b.brain if hasattr(b,"brain") else None
print("Brain attrs w/ superclass:", [a for a in dir(b) if 'super' in a.lower() or 'cell' in a.lower()])
sc = getattr(b, "_fb", None)
print("fb:", type(fb))
