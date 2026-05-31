class Person:

    # 让一个类的实例或对象可以像函数一样被调用
    def __call__(self, name):
        print("__call__" + "hello " + name)
    
    def hello(self, name):
        print(name)
    

person = Person()
person("ll")
person.hello("l;l")