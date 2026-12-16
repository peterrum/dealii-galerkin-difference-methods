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
  const unsigned int n_subdivisions = 2;
  const unsigned int fe_degree      = 1;

  FE_Q<dim> fe(fe_degree);

  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, 2 * n_subdivisions);

  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  DoFRenumbering::lexicographic(dof_handler);

  // note: from here vertex indices and dof indices should match

  AffineConstraints<double> constraints;

  // add dummy constraints
  for (unsigned int g = 0; g < 2; ++g)
    {
      for (unsigned int c = g; c < n_subdivisions; ++c)
        {
          const unsigned int i = n_subdivisions + 1 + c;
          const unsigned int j = n_subdivisions + (n_subdivisions - (c - g));

          const unsigned int dof_to_be_constrained =
            i + ((2 * n_subdivisions) + 1) * j;

          constraints.add_line(dof_to_be_constrained);
          constraints.add_entry(dof_to_be_constrained,
                                (i - 1) + ((2 * n_subdivisions) + 1) * j,
                                +2.0 * 0.5);
          constraints.add_entry(dof_to_be_constrained,
                                (i - 2) + ((2 * n_subdivisions) + 1) * j,
                                -1.0 * 0.5);
          constraints.add_entry(dof_to_be_constrained,
                                i + ((2 * n_subdivisions) + 1) * (j - 1),
                                +2.0 * 0.5);
          constraints.add_entry(dof_to_be_constrained,
                                i + ((2 * n_subdivisions) + 1) * (j - 2),
                                -1.0 * 0.5);
        }
    }

  constraints.close();

  // print constraints
  constraints.print(std::cout);

  // test
  Vector<double> vec(dof_handler.n_dofs());
  vec = 1;
  vec.print(std::cout);
  std::cout << std::endl;

  constraints.set_zero(vec);

  vec.print(std::cout);
  std::cout << std::endl;

  constraints.distribute(vec);

  vec.print(std::cout);
  std::cout << std::endl;
}