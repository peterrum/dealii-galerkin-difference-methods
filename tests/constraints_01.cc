// Simple test for constraints.

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>

using namespace dealii;

void
print(const Vector<double> &vec, const unsigned int n)
{
  std::cout << std::scientific << std::setprecision(3);

  for (unsigned int j = n; j-- > 0;)
    {
      for (unsigned int i = 0; i < n; ++i)
        std::cout << std::setw(11) << vec[j * n + i] << " ";

      std::cout << std::endl;
    }
  std::cout << std::endl;
}

int
main()
{
  const unsigned int dim            = 2;
  const unsigned int n_subdivisions = 4; // of one quadrant of a hypercube
  const unsigned int fe_degree      = 1;
  const unsigned int fe_degree_ext  = 2;
  const unsigned int n_ghost_layers = 2;

  AssertThrow(fe_degree_ext <= n_subdivisions, ExcNotImplemented());
  AssertThrow(n_ghost_layers <= n_subdivisions, ExcNotImplemented());

  FE_Q<dim> fe(fe_degree);

  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, 2 * n_subdivisions);

  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  DoFRenumbering::lexicographic(dof_handler);

  // note: from here vertex indices and dof indices should match

  // compute 1D extrapolation weights
  std::vector<double> weights(fe_degree_ext + 1, 1.0);
  for (unsigned int i = 0; i <= fe_degree_ext; ++i)
    for (unsigned int j = 0; j <= fe_degree_ext; ++j)
      if (i != j)
        weights[i] *=
          (-static_cast<double>(1.0) - j) / (static_cast<double>(i) - j);

  for (const auto &w : weights)
    std::cout << w << " ";
  std::cout << std::endl << std::endl;

  // create constraints
  AffineConstraints<double> constraints;

  for (unsigned int g = 0; g < n_ghost_layers; ++g)
    {
      for (unsigned int c = g; c < n_subdivisions; ++c)
        {
          const unsigned int i = n_subdivisions + 1 + c;
          const unsigned int j = n_subdivisions + (n_subdivisions - (c - g));

          const unsigned int dof_to_be_constrained =
            i + ((2 * n_subdivisions) + 1) * j;

          constraints.add_line(dof_to_be_constrained);

          for (unsigned int c = 0; c <= fe_degree_ext; ++c)
            constraints.add_entry(dof_to_be_constrained,
                                  (i - (c + 1)) +
                                    ((2 * n_subdivisions) + 1) * j,
                                  weights[c] * 0.5);

          for (unsigned int c = 0; c <= fe_degree_ext; ++c)
            constraints.add_entry(dof_to_be_constrained,
                                  i +
                                    ((2 * n_subdivisions) + 1) * (j - (c + 1)),
                                  weights[c] * 0.5);
        }
    }

  constraints.close();

  // print constraints
  constraints.print(std::cout);
  std::cout << std::endl;

  // test
  Vector<double> vec(dof_handler.n_dofs());

  for (unsigned int i = 0; i < (2 * n_subdivisions) + 1; ++i)
    for (unsigned int j = 0; j < (2 * n_subdivisions) + 1; ++j)
      if (i + j <= 3 * n_subdivisions + n_ghost_layers)
        vec[i + ((2 * n_subdivisions) + 1) * j] = i * j * j;

  print(vec, (2 * n_subdivisions) + 1);
  constraints.set_zero(vec);
  print(vec, (2 * n_subdivisions) + 1);
  constraints.distribute(vec);
  print(vec, (2 * n_subdivisions) + 1);
}