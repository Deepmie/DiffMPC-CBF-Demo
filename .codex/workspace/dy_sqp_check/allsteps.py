from scaling import *
for k in [61,*range(64,78)][int(sys.argv[2])::4]:
    test(k,'orig',1000)
