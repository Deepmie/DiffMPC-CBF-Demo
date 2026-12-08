class A:
    def __init__(self, **kwargs):
        self._data = kwargs
    
        print(self._data)


if __name__ == '__main__':
    a = A(dog = 'wwww', age = 18, year = 'uid')

    