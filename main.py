import knn

model = knn.AutoAnalogs('example_stores.csv', 'new_site1.csv')

# model.show_analogs()
model.show_graph()
# model.export_analogs('export1.csv')
