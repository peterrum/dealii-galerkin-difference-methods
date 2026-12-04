// Test wave equation: ghost basis.
//
// Optional: express ghost basis as extrapolation of inner basis. This leads to
// the same (reduced) system as modified basis.

#include <deal.II/base/convergence_table.h>
#include <deal.II/base/discrete_time.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/time_stepping.h>
#include <deal.II/base/time_stepping.templates.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_sparsity_pattern.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gdm/fe.h>

#include "wave_gdm.h"


using namespace dealii;


template <int dim>
void
test(const unsigned int n_subdivisions_1D,
     const unsigned int fe_degree,
     ConvergenceTable  &table)
{
  using VectorType      = LinearAlgebra::distributed::Vector<double>;
  using BlockVectorType = LinearAlgebra::distributed::BlockVector<double>;

  const unsigned int n_ghost_cells   = fe_degree / 2;
  const double       dx              = 2.0 / n_subdivisions_1D;
  const double       cfl             = 0.2;
  const double       delta_t         = dx * cfl;
  const bool         apply_extension = true;

  const TimeStepping::runge_kutta_method runge_kutta_method =
    get_runge_kutta_method(fe_degree + 1);

  MappingQ1<dim> mapping;
  QGauss<dim>    quadrature(fe_degree + 1);

  AffineConstraints<double> constraints;

  if (apply_extension)
    {
      AssertThrow(fe_degree >= 1 && fe_degree % 2 == 1, ExcNotImplemented());
      AssertThrow(n_ghost_cells == (fe_degree - 1) / 2, ExcInternalError());
      AssertThrow(n_subdivisions_1D >= fe_degree, ExcInternalError());

      const unsigned int left  = n_ghost_cells;
      const unsigned int right = left + n_subdivisions_1D;

      for (unsigned int g = 1; g <= n_ghost_cells; ++g)
        {
          std::vector<double> weights(fe_degree + 1, 1.0);

          for (unsigned int i = 0; i <= fe_degree; ++i)
            for (unsigned int j = 0; j <= fe_degree; ++j)
              if (i != j)
                weights[i] *=
                  (-static_cast<double>(g) - j) / (static_cast<double>(i) - j);

          constraints.add_line(left - g);
          for (unsigned int i = 0; i <= fe_degree; ++i)
            constraints.add_entry(left - g, left + i, weights[i]);

          constraints.add_line(right + g);
          for (unsigned int i = 0; i <= fe_degree; ++i)
            constraints.add_entry(right + g, right - i, weights[i]);
        }
    }

  constraints.close();

  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria,
                                       n_subdivisions_1D + 2 * n_ghost_cells,
                                       -1.0 - dx * n_ghost_cells,
                                       +1.0 + dx * n_ghost_cells);

  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(FE_Q<dim>(1));

  const auto hp_fe =
    GDM::generate_fe_collection<dim>(GDM::generate_polynomials_1D(fe_degree),
                                     1);

  const auto        &fe              = hp_fe[n_ghost_cells];
  const unsigned int n_dofs_per_cell = fe.n_dofs_per_cell();

  const auto exact_solution =
    std::make_shared<ScalarFunctionFromFunctionObject<dim>>(
      [](const auto t, const auto &p) {
        const auto r = p.norm();

        if (dim == 1)
          {
            const auto wave_number = 1.0 * numbers::PI;
            return std::cos(wave_number * r) * std::cos(wave_number * t);
          }
        else
          AssertThrow(false, ExcNotImplemented());
      });

  BlockVectorType solution(2);
  solution.block(0).reinit(dof_handler.n_dofs());
  solution.block(1).reinit(dof_handler.n_dofs());
  VectorTools::interpolate(dof_handler, *exact_solution, solution.block(0));

  TrilinosWrappers::SparsityPattern sparsity_pattern;
  TrilinosWrappers::SparseMatrix    mass_matrix;
  TrilinosWrappers::SparseMatrix    stiffness_matrix;

  // allocate memory for mass matrix
  {
    sparsity_pattern.reinit(dof_handler.n_dofs(), dof_handler.n_dofs());

    std::vector<types::global_dof_index> dof_indices;
    for (const auto &cell : tria.active_cell_iterators())
      if ((cell->active_cell_index() >= n_ghost_cells) &&
          (cell->active_cell_index() < n_subdivisions_1D + n_ghost_cells))
        {
          dof_indices.resize(n_dofs_per_cell);

          for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
            dof_indices[i] = cell->active_cell_index() - n_ghost_cells + i;

          constraints.add_entries_local_to_global(dof_indices,
                                                  sparsity_pattern);
        }

    sparsity_pattern.compress();

    mass_matrix.reinit(sparsity_pattern);
    stiffness_matrix.reinit(sparsity_pattern);
  }

  // compute mass and stiffness matrix
  FEValues<dim> fe_values(mapping,
                          fe,
                          quadrature,
                          update_JxW_values | update_values | update_gradients);


  std::vector<types::global_dof_index> dof_indices;
  for (const auto &cell : tria.active_cell_iterators())
    if ((cell->active_cell_index() >= n_ghost_cells) &&
        (cell->active_cell_index() < n_subdivisions_1D + n_ghost_cells))
      {
        fe_values.reinit(cell);

        FullMatrix<double> mass_cell_matrix(n_dofs_per_cell, n_dofs_per_cell);
        FullMatrix<double> stiffness_cell_matrix(n_dofs_per_cell,
                                                 n_dofs_per_cell);

        for (const unsigned int q_index : fe_values.quadrature_point_indices())
          for (const unsigned int i : fe_values.dof_indices())
            for (const unsigned int j : fe_values.dof_indices())
              mass_cell_matrix(i, j) += fe_values.shape_value(i, q_index) *
                                        fe_values.shape_value(j, q_index) *
                                        fe_values.JxW(q_index);

        for (const unsigned int q_index : fe_values.quadrature_point_indices())
          for (const unsigned int i : fe_values.dof_indices())
            for (const unsigned int j : fe_values.dof_indices())
              stiffness_cell_matrix(i, j) -= fe_values.shape_grad(i, q_index) *
                                             fe_values.shape_grad(j, q_index) *
                                             fe_values.JxW(q_index);

        // get indices
        dof_indices.resize(n_dofs_per_cell);

        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          dof_indices[i] = cell->active_cell_index() - n_ghost_cells + i;

        constraints.distribute_local_to_global(mass_cell_matrix,
                                               dof_indices,
                                               mass_matrix);
        constraints.distribute_local_to_global(stiffness_cell_matrix,
                                               dof_indices,
                                               stiffness_matrix);
      }

  mass_matrix.compress(VectorOperation::values::add);
  stiffness_matrix.compress(VectorOperation::values::add);

  // create direct solver
  TrilinosWrappers::SolverDirect mass_matrix_solver;
  mass_matrix_solver.initialize(mass_matrix);



  // Define rhs of ODE
  const auto fu_rhs = [&](const double time, const BlockVectorType &solution) {
    (void)time;

    BlockVectorType result;
    result.reinit(solution);
    VectorType vec_rhs;
    vec_rhs.reinit(solution.block(0));

    // du/dt = v
    result.block(0) = solution.block(1);

    // dv/dt = f(t, u)
    stiffness_matrix.vmult(vec_rhs, solution.block(0));
    mass_matrix_solver.solve(result.block(1), vec_rhs);

    return result;
  };

  unsigned int counter = 0;
  double       error   = 0.0;

  const auto postprocess = [&](const double time, const VectorType &solution) {
    if (true)
      {
        DataOutBase::VtkFlags flags;
        flags.write_higher_order_cells = true;

        DataOut<dim> data_out;
        data_out.set_flags(flags);
        data_out.attach_triangulation(tria);
        data_out.add_data_vector(dof_handler, solution, "solution_lin");

        data_out.set_cell_selection(
          [&](const typename Triangulation<dim>::cell_iterator &cell) {
            return (cell->active_cell_index() >= n_ghost_cells) &&
                   (cell->active_cell_index() <
                    n_subdivisions_1D + n_ghost_cells);
          });

        DoFHandler<dim> dof_handler_solution;
        if (exact_solution)
          {
            exact_solution->set_time(time);

            dof_handler_solution.reinit(tria);
            dof_handler_solution.distribute_dofs(FE_Q<dim>(fe_degree));

            LinearAlgebra::distributed::Vector<double> analytical_solution(
              dof_handler_solution.n_dofs());
            VectorTools::interpolate(mapping,
                                     dof_handler_solution,
                                     *exact_solution,
                                     analytical_solution);
            data_out.add_data_vector(dof_handler_solution,
                                     analytical_solution,
                                     "solution_ana");

            analytical_solution = 0.0;

            FEValues<dim> fe_values(
              mapping,
              fe,
              Quadrature<dim>(
                dof_handler_solution.get_fe().get_unit_support_points()),
              update_values);

            for (const auto &cell : tria.active_cell_iterators())
              if ((cell->active_cell_index() >= n_ghost_cells) &&
                  (cell->active_cell_index() <
                   n_subdivisions_1D + n_ghost_cells))
                {
                  fe_values.reinit(cell);

                  std::vector<types::global_dof_index> dof_indices(
                    fe_values.dofs_per_cell);

                  for (unsigned int i = 0; i < fe_values.dofs_per_cell; ++i)
                    dof_indices[i] =
                      cell->active_cell_index() - n_ghost_cells + i;

                  std::vector<double> quadrature_values(
                    fe_values.n_quadrature_points);
                  fe_values.get_function_values(solution,
                                                dof_indices,
                                                quadrature_values);

                  cell->as_dof_handler_iterator(dof_handler_solution)
                    ->get_dof_indices(dof_indices);

                  for (unsigned int i = 0; i < dof_indices.size(); ++i)
                    analytical_solution[dof_indices[i]] = quadrature_values[i];
                }

            data_out.add_data_vector(dof_handler_solution,
                                     analytical_solution,
                                     "solution");
          }

        const std::string file_name =
          "results_" + std::to_string(counter) + ".vtu";
        counter++;

        // write data
        data_out.build_patches(
          mapping,
          fe_degree,
          DataOut<dim>::CurvedCellRegion::curved_inner_cells);
        data_out.write_vtu_in_parallel(file_name,
                                       dof_handler.get_mpi_communicator());
      }


    if (exact_solution)
      {
        exact_solution->set_time(time);

        FEValues<dim> fe_values(mapping,
                                fe,
                                QGauss<dim>(fe_degree + 3),
                                update_values | update_JxW_values |
                                  update_quadrature_points);

        error = 0.0;

        for (const auto &cell : tria.active_cell_iterators())
          if ((cell->active_cell_index() >= n_ghost_cells) &&
              (cell->active_cell_index() < n_subdivisions_1D + n_ghost_cells))
            {
              fe_values.reinit(cell);

              std::vector<types::global_dof_index> dof_indices(
                fe_values.dofs_per_cell);

              for (unsigned int i = 0; i < fe_values.dofs_per_cell; ++i)
                dof_indices[i] = cell->active_cell_index() - n_ghost_cells + i;

              std::vector<double> quadrature_values(
                fe_values.n_quadrature_points);
              fe_values.get_function_values(solution,
                                            dof_indices,
                                            quadrature_values);

              for (const unsigned int q_index :
                   fe_values.quadrature_point_indices())
                error += std::pow(quadrature_values[q_index] -
                                    exact_solution->value(
                                      fe_values.quadrature_point(q_index)),
                                  2.0) *
                         fe_values.JxW(q_index);
            }

        error = std::sqrt(error);
      }
  };

  // Perform time stepping
  DiscreteTime time(0, 1, delta_t);

  TimeStepping::MyExplicitRungeKutta<BlockVectorType> rk;
  rk.initialize(runge_kutta_method);

  postprocess(0.0, solution.block(0));

  while ((time.is_at_end() == false))
    {
      rk.evolve_one_time_step(fu_rhs,
                              time.get_current_time(),
                              time.get_next_step_size(),
                              solution);

      constraints.distribute(solution.block(0));

      postprocess(time.get_current_time() + time.get_next_step_size(),
                  solution.block(0));

      time.advance_time();
    }

  table.add_value("n_cells", n_subdivisions_1D);
  table.add_value("degree", fe_degree);

  table.add_value("error", error);
  table.set_scientific("error", true);
  table.evaluate_convergence_rates(
    "error", "n_cells", ConvergenceTable::RateMode::reduction_rate_log2, dim);
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  const int          dim                    = 1;
  const unsigned int fe_degree              = 3;
  const unsigned int n_subdivisions_1D_min  = 10;
  const unsigned int n_subdivisions_1D_max  = 40;
  const unsigned int n_subdivisions_1D_step = 10;

  ConvergenceTable table;

  for (unsigned int n_subdivisions_1D = n_subdivisions_1D_min;
       n_subdivisions_1D <=
       std::max(n_subdivisions_1D_min, n_subdivisions_1D_max);
       n_subdivisions_1D += n_subdivisions_1D_step)
    {
      test<dim>(n_subdivisions_1D, fe_degree, table);
    }

  table.write_text(std::cout);
}