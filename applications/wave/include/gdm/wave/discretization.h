#pragma once

#include <deal.II/base/function.h>
#include <deal.II/base/function_signed_distance.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/mapping_q_cache.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/non_matching/fe_immersed_values.h>
#include <deal.II/non_matching/fe_values.h>
#include <deal.II/non_matching/mesh_classifier.h>

#include <gdm/system.h>
#include <gdm/wave/parameters.h>

using namespace dealii;

template <unsigned int dim, typename Number>
class Discretization
{
public:
  using VectorType = LinearAlgebra::distributed::Vector<Number>;

  Discretization() = default;

  void
  reinit(const Parameters<dim> &params)
  {
    // settings
    const unsigned int fe_degree           = params.fe_degree;
    const unsigned int n_subdivisions_1D   = params.n_subdivisions_1D;
    const unsigned int n_components        = params.n_components;
    const unsigned int level_set_fe_degree = params.level_set_fe_degree;
    const double       geometry_left       = params.geometry_left;
    const double       geometry_right      = params.geometry_right;
    const auto         level_set_function  = params.level_set_function;
    // level_set_function  = params.level_set_function;

    const MPI_Comm comm = MPI_COMM_WORLD;

    // Create GDM system
    system =
      std::make_shared<GDM::System<dim>>(comm, fe_degree, n_components, true);

    // Create mesh
    system->subdivided_hyper_cube(n_subdivisions_1D,
                                  geometry_left,
                                  geometry_right);

    const auto &tria = system->get_triangulation();

    dx = (geometry_right - geometry_left) / n_subdivisions_1D;

    // Create mapping
    if (params.mapping_q_cache_function)
      {
        MappingQ1<dim> mapping_q1;

        MappingQCache<dim> mapping_q_cache(1 /*TODO*/);

        mapping_q_cache.initialize(
          mapping_q1,
          tria,
          [&](const auto &, const auto &p) {
            return params.mapping_q_cache_function(p);
          },
          false);

        mapping.push_back(mapping_q_cache);
      }
    else
      mapping.push_back(MappingQ1<dim>());

    // Categorize cells
    system->categorize();

    // level set and classify cells
    level_set_dof_handler.reinit(tria);
    level_set_dof_handler.distribute_dofs(FE_Q<dim>(level_set_fe_degree));

    level_set.reinit(level_set_dof_handler.locally_owned_dofs(),
                     DoFTools::extract_locally_relevant_dofs(
                       level_set_dof_handler),
                     comm);

    mesh_classifier =
      std::make_shared<NonMatching::MeshClassifier<dim>>(level_set_dof_handler,
                                                         level_set);

    VectorTools::interpolate(level_set_dof_handler,
                             *level_set_function,
                             level_set);

    level_set.update_ghost_values();
    mesh_classifier->reclassify();

    const std::vector<Point<dim>> &all_vertices = tria.get_vertices();
    std::vector<bool>              inside(all_vertices.size());
    for (unsigned int k = 0; k < all_vertices.size(); ++k)
      inside[k] = (level_set_function->value(all_vertices[k]) <= 0.0);

    unsigned int left  = numbers::invalid_unsigned_int;
    unsigned int right = numbers::invalid_unsigned_int;
    for (unsigned int k = 0; k < all_vertices.size(); ++k)
      if (inside[k])
        {
          if (left == numbers::invalid_unsigned_int)
            left = k;
          right = k;
        }

    const unsigned int n_nodes = static_cast<unsigned int>(all_vertices.size());
    if (level_set_function->value(all_vertices[left]) < 0 && left > 0)
      {
        left -= 1;
      }

    if (level_set_function->value(all_vertices[right]) < 0 &&
        right < n_nodes - 1)
      {
        right += 1;
      }

    const unsigned int n_ghost_left  = fe_degree / 2;
    const unsigned int n_ghost_right = (fe_degree - 1) / 2;

    // left  = std::max(left, n_ghost_left);
    // right = std::min(right, n_nodes - 1 - n_ghost_right);

    for (unsigned int g = 1; g <= n_ghost_left; ++g)
      {
        std::vector<double> weights(fe_degree + 1, 1.0);

        for (unsigned int i = 0; i <= fe_degree; ++i)
          for (unsigned int j = 0; j <= fe_degree; ++j)
            if (i != j)
              weights[i] *=
                (-static_cast<double>(g) - j) / (static_cast<double>(i) - j);

        if (left >= g)
          {
            constraints.add_line(left - g);
            for (unsigned int i = 0; i <= fe_degree; ++i)
              constraints.add_entry(left - g, left + i, weights[i]);
          }

        if (g <= n_ghost_right)
          {
            if (right + g <= n_nodes - 1)
              {
                constraints.add_line(right + g);
                for (unsigned int i = 0; i <= fe_degree; ++i)
                  constraints.add_entry(right + g, right - i, weights[i]);
              }
          }
      }

    constraints.close();

    quadrature_1D   = QGauss<1>(fe_degree + 1);
    face_quadrature = QGauss<dim - 1>(fe_degree + 1);

    this->partitioner = std::make_shared<Utilities::MPI::Partitioner>(
      system->locally_owned_dofs(),
      system->locally_relevant_dofs(constraints),
      comm);
  }

  const GDM::System<dim> &
  get_system() const
  {
    return *system;
  }

  const hp::FECollection<dim> &
  get_fe() const
  {
    return system->get_fe();
  }

  unsigned int
  get_fe_degree() const
  {
    return system->get_fe_degree();
  }

  const DoFHandler<dim> &
  get_dof_handler() const
  {
    return system->get_dof_handler();
  }

  const hp::MappingCollection<dim> &
  get_mapping() const
  {
    return mapping;
  }

  const Quadrature<1> &
  get_quadrature_1D() const
  {
    return quadrature_1D;
  }

  const Quadrature<dim - 1>
  get_face_quadrature() const
  {
    return face_quadrature;
  }

  const AffineConstraints<Number> &
  get_affine_constraints() const
  {
    return constraints;
  }

  void
  initialize_dof_vector(VectorType &vec) const
  {
    vec.reinit(this->partitioner);
  }

  const DoFHandler<dim> &
  get_level_set_dof_handler() const
  {
    return level_set_dof_handler;
  }

  const VectorType &
  get_level_set() const
  {
    return level_set;
  }

  const NonMatching::MeshClassifier<dim> &
  get_mesh_classifier() const
  {
    return *mesh_classifier;
  }

  const Function<dim> &
  get_level_set_function() const
  {
    return *level_set_function;
  }

  double
  get_dx() const
  {
    return dx;
  }

private:
  std::shared_ptr<GDM::System<dim>> system;
  hp::MappingCollection<dim>        mapping;
  Quadrature<1>                     quadrature_1D;
  Quadrature<dim - 1>               face_quadrature;
  AffineConstraints<Number>         constraints;

  std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;

  DoFHandler<dim>                                   level_set_dof_handler;
  VectorType                                        level_set;
  std::shared_ptr<NonMatching::MeshClassifier<dim>> mesh_classifier;
  std::shared_ptr<Function<dim>>                    level_set_function;
  double                                            dx;
};
