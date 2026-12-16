// Simple test for constraints.

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>

using namespace dealii;

int
main()
{
  const unsigned int dim            = 2;
  const unsigned int n_subdivisions = 20;
  const unsigned int fe_degree      = 1;

  FE_Q<dim> fe(fe_degree);

  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, n_subdivisions);

  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  DoFRenumbering::lexicographic(dof_handler);

  // note: from here vertex indices and dof indices should match

  AffineConstraints<double> constraints;

  // add dummy constraints
  const unsigned int dof_to_be_constrained = 2 + (n_subdivisions + 1) * 3;
  constraints.add_line(dof_to_be_constrained);
  constraints.add_entry(dof_to_be_constrained,
                        1 + (n_subdivisions + 1) * 3,
                        0.5);
  constraints.add_entry(dof_to_be_constrained,
                        2 + (n_subdivisions + 1) * 2,
                        0.5);

  constraints.close();

  // print constraints
  constraints.print(std::cout);
}