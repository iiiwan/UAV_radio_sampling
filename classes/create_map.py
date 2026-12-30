import random
import cupy as cp
import numpy as np

from .obstacle import obstacle_construction_withsource

"""
Shadow fading model
"""
def f_shadowing_covariance(m_distance):
    shadowing_std = cp.sqrt(10)
    shadowing_correlation_dist = 200
    result = (shadowing_std ** 2) * (0.5 ** (m_distance / shadowing_correlation_dist))
    return result

def shadowing_realization(m_distance, num_points_x, num_points_y):
    m_covariance = f_shadowing_covariance(m_distance)
    v_shadowing = cp.random.multivariate_normal(mean=cp.zeros((num_points_x * num_points_y,)),
                                               cov=m_covariance)
    return cp.reshape(v_shadowing, (num_points_y, num_points_x))

def dbm_to_watt(array):
    return 10**((array - 30) / 10)

def watt_to_dbm(array):
    assert (array > 0).all()
    return 10 * cp.log10(array) + 30

def natural_to_dB(array):
    return 10 * cp.log10(array / 10)

def f_free_space_gain(distance):
    frequency = 2.4e9
    emw_speed_c = 3e8
    wavelength = emw_speed_c / frequency
    antenna_gain_tr = 0
    antenna_gain_rec = 0

    return antenna_gain_tr + antenna_gain_rec - natural_to_dB((distance ** 2) * wavelength ** 2)

def get_distance_to_grid_points(v_point, num_points_x, num_points_y, t_coordinates):
    t_repeated_point = cp.repeat(cp.repeat(cp.reshape(v_point, (3, 1, 1)), num_points_y, axis=1), num_points_x, axis=2)
    return cp.linalg.norm(t_coordinates - t_repeated_point, ord=2, axis=0)

def get_distance_matrix(t_coordinates, num_points_x, num_points_y):
    m_all_points = cp.reshape(t_coordinates, (1, 3, -1))
    tcol_all_points = cp.transpose(m_all_points, axes=(1, 2, 0))
    tcol_all_points_repeated = cp.repeat(tcol_all_points, num_points_x * num_points_y, axis=2)

    m_all_distances = cp.linalg.norm(tcol_all_points_repeated - cp.transpose(tcol_all_points_repeated, axes=(0, 2, 1)),
                                     ord=2, axis=0)
    return m_all_distances

def REM_map_create(size):
    """
    Generate the grid representation of the target area.
    """
    # Grid resolution
    gridpoint_spacing = 5
    # Number of grid points along the x axis
    num_points_x = size
    # Number of grid points along the y axis
    num_points_y = size
    # Height of the receiving plane
    height = 0
    # Horizontal coordinates: integers from 0 to num_points_x - 1 scaled by gridpoint_spacing
    v_x_coords = np.arange(0, num_points_x) * gridpoint_spacing
    # Vertical coordinates: descending integers from num_points_y - 1 to 0
    v_y_coords = np.arange(num_points_y - 1, -1, step=-1) * gridpoint_spacing
    # Build the grid coordinates with np.meshgrid
    x_coords, y_coords = np.meshgrid(v_x_coords, v_y_coords, indexing='xy')
    # Height coordinate array
    z_coords = height * np.ones((num_points_y, num_points_x))
    t_coordinates = np.array([x_coords, y_coords, z_coords])

    # Transfer the coordinates to the GPU
    t_coordinates = cp.asarray(t_coordinates)
    # Pairwise distance matrix between all grid points
    m_distance = get_distance_matrix(t_coordinates, num_points_x, num_points_y)

    """
    Place the transmitters on the grid
    """
    # Number of transmitters
    num_sources = random.randint(2, 3)
    # Transmitter height
    source_height = 10
    # Transmit power of each transmitter
    v_source_power = -55 * cp.ones(shape=(num_sources,))
    # Minimum separation between transmitters
    min_distance = gridpoint_spacing * num_points_x / 3
    # Randomly sampled transmitter locations
    m_source_locations = cp.full((3, num_sources), fill_value=0.0, dtype=float)
    # Two-dimensional transmitter positions
    source_positions = []
    for ind_point in range(num_sources):

        while True:
            # Draw a candidate transmitter location
            x_coord = cp.random.uniform((min(t_coordinates[0, 0])), (max(t_coordinates[0, 0])))
            y_coord = cp.random.uniform((min(t_coordinates[1, :, 0])), (max(t_coordinates[1, :, 0])))
            new_position = (x_coord, y_coord)

            # Enforce the minimum separation from the transmitters placed so far
            if all(cp.sqrt((new_position[0] - pos[0]) ** 2 + (new_position[1] - pos[1]) ** 2) >= min_distance for pos in
                   source_positions):
                source_positions.append(new_position)
                z_coord = t_coordinates[2, 0, 0]
                m_source_locations[:, ind_point] = cp.array([x_coord, y_coord, z_coord])
                break
    m_source_locations[2, :] = source_height
    # Snap the transmitter positions to the grid with CuPy
    source_positions = cp.array(source_positions)
    source_positions = cp.round(source_positions / gridpoint_spacing)
    source_positions = [(int(x), int(num_points_y - y)) for x, y in source_positions]

    obs_map = obstacle_construction_withsource(size, source_positions)

    """
    Synthesise the radio map
    """
    t_power_map = cp.full((num_sources, num_points_y, num_points_x), fill_value=0.0, dtype=float)
    for ind_source in range(num_sources):
        # Base power: transmit power plus free-space path gain
        distance = get_distance_to_grid_points(m_source_locations[:, ind_source], num_points_x, num_points_y,
                                               t_coordinates)
        m_base_power = (v_source_power[ind_source] +
                        f_free_space_gain(distance))

        t_power_map[ind_source, :, :] = m_base_power
        # Superimpose the shadow fading realisation
        t_power_map[ind_source, :, :] -= shadowing_realization(m_distance, num_points_x, num_points_y)
    m_true_map = watt_to_dbm(np.sum(dbm_to_watt(t_power_map), axis=0))

    return m_true_map, obs_map


