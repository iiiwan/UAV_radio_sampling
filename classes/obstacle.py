import random
import numpy as np
import matplotlib.pyplot as plt

# Keep the area around each transmitter free of buildings
def obstacle_construction_withsource(map_len, source_positions, map_show=False):
    # Initialise a map_len x map_len occupancy grid without buildings
    grid = np.zeros((map_len, map_len), dtype=int)

    # Number of buildings placed on the map
    num_buildings = random.randint(int(map_len/5), int(map_len/5) + 5)  # 20 to 30 buildings

    for _ in range(num_buildings):
        building_placed = False
        while not building_placed:
            # Random footprint of the building (width and height)
            building_width = random.randint(int(map_len/20), int(map_len/10))
            building_height = random.randint(int(map_len/20), int(map_len/10))

            # Random top-left corner of the building
            start_x = random.randint(0, map_len - building_width)
            start_y = random.randint(0, map_len - building_height)

            # Reject footprints overlapping an existing building
            if np.all(grid[start_x:start_x + building_width, start_y:start_y + building_height] == 0):
                # Place the building at the selected footprint
                grid[start_x:start_x + building_width, start_y:start_y + building_height] = 1
                building_placed = True

    # Reserve an exclusion zone around each transmitter
    for pos in source_positions:
        center_y, center_x = pos
        # Boundaries of the exclusion zone
        lower_x = max(0, center_x - int(map_len/10))  # x coordinate of the upper-left corner
        upper_x = min(map_len, center_x + int(map_len/10))  # x coordinate of the lower-right corner
        lower_y = max(0, center_y - int(map_len/10))  # y coordinate of the upper-left corner
        upper_y = min(map_len, center_y + int(map_len/10))  # y coordinate of the lower-right corner

        # Clear the buildings inside the exclusion zone
        grid[lower_x:upper_x, lower_y:upper_y] = 0

    if map_show:
        # Visualise the occupancy grid
        plt.figure(figsize=(8, 8))
        plt.imshow(grid, cmap='Greys', interpolation='nearest')
        plt.title('Map with Buildings')
        plt.colorbar(label='Building presence')
        plt.show()

    return grid