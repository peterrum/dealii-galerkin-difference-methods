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

#include <deal.II/base/exceptions.h>
#include <deal.II/base/point.h>

#include <deal.II/lac/lapack_full_matrix.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace dealii;

template <int dim>
void
create_extrapolation_stencil(const std::vector<Point<dim>> &points,
                             const Point<dim>              &point,
                             std::vector<double>           &weights,
                             const unsigned int             degree)
{
  static_assert(dim == 2, "Only implemented for dim == 2.");

  const unsigned int n_points = points.size();
  const unsigned int n_terms  = (degree + 1) * (degree + 2) / 2;

  AssertThrow(n_points >= n_terms,
              ExcMessage("Not enough points for extrapolation."));

  // Characteristic length for scaling the coordinates.
  double h = 0.0;

  for (const auto &p : points)
    h = std::max(h, p.distance(point));

  if (h == 0.0)
    h = 1.0;

  // Construct the multidimensional Vandermonde matrix.
  LAPACKFullMatrix<double> A(n_points, n_terms);

  for (unsigned int i = 0; i < n_points; ++i)
    {
      const double x = (points[i][0] - point[0]) / h;
      const double y = (points[i][1] - point[1]) / h;

      unsigned int k = 0;

      for (unsigned int d = 0; d <= degree; ++d)
        for (unsigned int a = 0; a <= d; ++a)
          {
            const unsigned int b = d - a;

            A(i, k++) = std::pow(x, a) * std::pow(y, b);
          }
    }

  // Compute the singular value decomposition A = U S V^T.
  A.compute_svd();

  const auto &U  = A.get_svd_u();
  const auto &Vt = A.get_svd_vt();

  const double tolerance = 1e-12 * A.singular_value(0);

  // Compute weights = U S^{-1} V^T e_0.
  weights.assign(n_points, 0.0);

  double residual_squared = 0.0;

  for (unsigned int k = 0; k < n_terms; ++k)
    {
      const double sigma = A.singular_value(k);

      if (sigma > tolerance)
        {
          const double factor = Vt(k, 0) / sigma;

          for (unsigned int i = 0; i < n_points; ++i)
            weights[i] += U(i, k) * factor;
        }
      else
        residual_squared += Vt(k, 0) * Vt(k, 0);
    }

  // std::cout << residual_squared << std::endl;
  //
  AssertThrow(std::sqrt(residual_squared) < 1e-10,
              ExcMessage("Polynomial reproduction is not possible."));
}

void
test(const bool higher_dim_extrapolation)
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
  std::vector<double> weights;

  if (!higher_dim_extrapolation)
    {
      weights.resize(fe_degree_ext + 1, 1.0);
      for (unsigned int i = 0; i <= fe_degree_ext; ++i)
        for (unsigned int j = 0; j <= fe_degree_ext; ++j)
          if (i != j)
            weights[i] *=
              (-static_cast<double>(1.0) - j) / (static_cast<double>(i) - j);

      for (const auto &w : weights)
        std::cout << w << " ";
      std::cout << std::endl << std::endl;
    }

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

          if (!higher_dim_extrapolation)
            {
              for (unsigned int c = 0; c <= fe_degree_ext; ++c)
                constraints.add_entry(dof_to_be_constrained,
                                      (i - (c + 1)) +
                                        ((2 * n_subdivisions) + 1) * j,
                                      weights[c] * 0.5);

              for (unsigned int c = 0; c <= fe_degree_ext; ++c)
                constraints.add_entry(dof_to_be_constrained,
                                      i + ((2 * n_subdivisions) + 1) *
                                            (j - (c + 1)),
                                      weights[c] * 0.5);
            }
          else
            {
              std::vector<types::global_dof_index> indices;
              std::vector<Point<dim>>              points;
              std::vector<double>                  weights;

              for (int jj = -static_cast<int>(fe_degree_ext + 1);
                   jj <= static_cast<int>(fe_degree_ext + 1);
                   ++jj)
                for (int ii = -static_cast<int>(fe_degree_ext + 1);
                     ii <= static_cast<int>(fe_degree_ext + 1);
                     ++ii)
                  {
                    if (!(ii == 0 && jj == 0))
                      if ((i + ii) < (2 * n_subdivisions + 1) &&
                          (j + jj) < (2 * n_subdivisions + 1))
                        if ((i + ii) + (j + jj) <= 3 * n_subdivisions + 0)
                          {
                            points.emplace_back(i + ii, j + jj);
                            indices.emplace_back(
                              (i + ii) + ((2 * n_subdivisions) + 1) * (j + jj));
                          }
                  }

              Point<dim> point(i, j);

              create_extrapolation_stencil(points,
                                           point,
                                           weights,
                                           fe_degree_ext);

              for (unsigned int p = 0; p < indices.size(); ++p)
                constraints.add_entry(dof_to_be_constrained,
                                      indices[p],
                                      weights[p]);
            }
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

int
main()
{
  test(false);
  test(true);
}