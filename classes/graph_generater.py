import heapq
import numpy as np
from .Utils import Utils
from .Graph import Graph, dijkstra
from sklearn.neighbors import NearestNeighbors

class graph_generater:

    def __init__(self, sample_size, allObs, start, k_size):
        # Side length of the discretised map
        self.length = 50
        # Number of generated candidate sampling locations
        self.sample_size = sample_size
        # Coordinates of the generated candidate sampling locations
        self.node_coords = np.array([])
        # Obstacle occupancy map
        self.allObs = allObs
        # Start position of the UAV
        self.start = np.array(start)

        self.graph = Graph()

        self.k_size = k_size
        self.dijkstra_dist = []
        self.dijkstra_prev = []
        self.gen_range = (0.1, 0.3)
        self.currcoord = [0, 0]
        self.curridx = 0

    def create_graph(self, seed=None, currocoord=None, curridx=None, saveImage=False):

        # Whether to render the map
        if saveImage:
            utils = Utils()
            utils.drawMap(self.allObs, self.start)

        # Whether a random seed is applied
        if seed is not None:
            np.random.seed(seed)

        # Anchor the graph at the current UAV position and sample reachable locations around it
        self.graph = Graph()
        self.node_coords = None
        self.currcoord = currocoord
        self.curridx = curridx
        self.genCoords(self.currcoord, self.curridx)

        # Build the local connectivity graph
        self.findNearestNeighbour(k=self.k_size)

        # Compute the shortest-path cost between all node pairs
        self.calcAllPathCost()


        return self.node_coords, self.graph.edges

    def genCoords(self, curr_coord, curr_idx):
        count = 0
        while count < self.sample_size + 2:
            new_coord = np.random.rand(1, 2)
            if np.linalg.norm(new_coord[0] - curr_coord) < self.gen_range[1] and np.linalg.norm(new_coord[0] - curr_coord) > \
                    self.gen_range[0] and self.checkIfCollisonFree(new_coord):
                if count == 0:
                    self.node_coords = new_coord
                else:
                    self.node_coords = np.concatenate((self.node_coords, new_coord), axis=0)
                count += 1
        self.start = self.start.reshape(1, 2)
        self.node_coords[curr_idx] = curr_coord

    def checkIfCollisonFree(self, point):
        """Check whether the generated point lies on an obstacle."""
        x, y = int(point[0][0] * (self.length-1)), int(point[0][1] * (self.length-1))  # map the point onto the 50x50 obstacle grid
        if 0 <= x < self.length and 0 <= y < self.length:  # the point must lie inside the map
            return self.allObs[x, y] == 0  # 0 denotes a free cell, 1 denotes a building blockage
        return False

    def findNearestNeighbour(self, k):
        X = self.node_coords
        knn = NearestNeighbors(n_neighbors=k)
        knn.fit(X)
        distances, indices = knn.kneighbors(X)

        for i, p in enumerate(X):
            # Ignoring nearest neighbour - nearest neighbour is the point itself
            for j, neighbour in enumerate(X[indices[i][:]]):
                # An unreachable neighbour is penalised with a large edge cost
                if self.checkLineCollision(p, neighbour):
                    length = 999
                else:
                    length = distances[i, j]
                a = str(self.findNodeIndex(p))
                b = str(self.findNodeIndex(neighbour))
                self.graph.add_node(a)
                self.graph.add_edge(a, b, length)

    def checkLineCollision(self, start_line, end_line):
        x0, y0 = start_line[0] * 50, start_line[1] * 50
        x1, y1 = end_line[0] * 50, end_line[1] * 50
        line_points = self.bresenham(x0, y0, x1, y1)

        for x, y in line_points:
            if self.allObs[x, y] == 1:  # If the grid cell is an obstacle
                return True
        return False

    def bresenham(self, x0, y0, x1, y1):
        """Bresenham's Line Algorithm to get all the grid points between two points."""
        xmin = min(x0, x1)
        xmax = max(x0, x1)
        ymin = min(y0, y1)
        ymax = max(y0, y1)

        xcal = range(int(np.ceil(xmin)), int(np.floor(xmax)) + 1)
        ycal = range(int(np.ceil(ymin)), int(np.floor(ymax)) + 1)
        pt0 = [[x0, y0], [x1, y1]]

        for xi in xcal:
            pt00 = self.calLineCrossPt([x0, y0], [x1, y1], [xi, ymin], [xi, ymax])
            pt0.append([xi, pt00[1]])
        for yi in ycal:
            pt01 = self.calLineCrossPt([x0, y0], [x1, y1], [xmin, yi], [xmax, yi])
            pt0.append([pt01[0], yi])
        pt0 = np.unique(pt0, axis=0)

        ptInd = []
        for i in range(0, len(pt0) - 1):
            tmpDist = np.sqrt((pt0[i][0] - pt0[i + 1][0]) ** 2 + (pt0[i][1] - pt0[i + 1][1]) ** 2)
            if tmpDist < np.spacing(20):
                continue
            xind = np.max([int(np.ceil(pt0[i][0])), int(np.ceil(pt0[i + 1][0]))]) - 1
            yind = np.max([int(np.ceil(pt0[i][1])), int(np.ceil(pt0[i + 1][1]))]) - 1
            ptInd.append([xind, yind])

        return ptInd

    def calLineCrossPt(self, pt11, pt12, pt21, pt22):
        [x1, y1] = pt11
        [x2, y2] = pt12
        [x3, y3] = pt21
        [x4, y4] = pt22
        x0 = -10
        y0 = -10

        if abs((x3 - x4) * (y1 - y2) - (x1 - x2) * (y3 - y4)) > np.spacing(20):
            x0 = ((x3 - x4) * (x2 * y1 - x1 * y2) - (x1 - x2) * (x4 * y3 - x3 * y4)) / \
                 ((x3 - x4) * (y1 - y2) - (x1 - x2) * (y3 - y4))
            y0 = ((y3 - y4) * (y2 * x1 - y1 * x2) - (y1 - y2) * (y4 * x3 - y3 * x4)) / \
                 ((y3 - y4) * (x1 - x2) - (y1 - y2) * (x3 - x4))
        # Smallest representable difference of a floating-point number close to 20
        elif abs(y1 - y2) < np.spacing(20):
            x0 = x1
            y0 = y1
        elif abs(x1 - x2) < np.spacing(20):
            x0 = x1
            y0 = y1

        pt0 = [x0, y0]
        return pt0

    def findNodeIndex(self, p):
        return np.where(np.linalg.norm(self.node_coords - p, axis=1) < 1e-5)[0][0]

    def calcAllPathCost(self):
        for coord in self.node_coords:
            startNode = str(self.findNodeIndex(coord))
            dist, prev = dijkstra(self.graph, startNode)
            self.dijkstra_dist.append(dist)
            self.dijkstra_prev.append(prev)

    def findPointsFromNode(self, n):
        return self.node_coords[int(n)]

    def mycaldistance(self, current, destination):
        start_node = str(self.findNodeIndex(current))
        end_node = str(self.findNodeIndex(destination))
        # Step 1: Initialize distances and previous nodes
        distances = {node: float('inf') for node in self.graph.nodes}
        previous_nodes = {node: None for node in self.graph.nodes}
        distances[start_node] = 0

        # Priority queue to process nodes, initially contains the start node
        priority_queue = [(0, start_node)]

        while priority_queue:
            # Step 2: Extract the node with the smallest distance
            current_distance, current_node = heapq.heappop(priority_queue)

            # Step 3: Early exit if we reach the end node
            if current_node == end_node:
                break

            # Step 4: Explore neighbors
            if current_node in self.graph.edges:
                for neighbor, edge in self.graph.edges[current_node].items():
                    distance = current_distance + edge.length
                    if distance < distances[neighbor]:
                        # Update the distance to the neighbor
                        distances[neighbor] = distance
                        # Record the path
                        previous_nodes[neighbor] = current_node
                        # Push the neighbor to the priority queue
                        heapq.heappush(priority_queue, (distance, neighbor))
        # Step 5: Reconstruct the shortest path
        path = []
        current_node = end_node
        while previous_nodes[current_node] is not None:
            path.insert(0, current_node)
            current_node = previous_nodes[current_node]
        if path:
            path.insert(0, start_node)
        return distances[end_node], path
