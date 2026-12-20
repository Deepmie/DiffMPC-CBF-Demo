import sys
from replay import replay

if __name__=='__main__':
    replay(sys.argv[1],sys.argv[2:],split=True)
