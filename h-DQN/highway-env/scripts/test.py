import torch
import highway_env
import gym 
import numpy as np
import random 
import matplotlib 
import pandas as pd
from matplotlib import pyplot as plt
class Car():
    def __init__(self, make, model, year):
        self.make = make
        self.model = model

        self.year = year
        self.odometer_reading = 0
 
    def get_descriptive_name(self):
        long_name = str(self.year) + ' ' + self.make + ' ' + self.model
        return long_name.title()
 
    def read_odometer(self):
        print("This car has " + str(self.odometer_reading) + " miles on it.")
 
    def update_odometer(self, mileage):
         if mileage >= self.odometer_reading:
            self.odometer_reading = mileage
         else:
            print("You can't roll back an odometer!")
 

class ElectricCar(): 
    def __init__(self, car): 
        self.car=car
 
my_tesla = Car('tesla', 'model s', 2016) 
agent= ElectricCar(my_tesla)
agent.car.year=1
print(agent.car.year)
print(my_tesla.year) 