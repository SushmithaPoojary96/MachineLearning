from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017/')

db = client['CustomerSegmentationDB']

customers_collection = db['Customers']

print("Connected Sucessfully to MongoDB")

customers = customers_collection.find()

for customer in customers:
    print(customer)