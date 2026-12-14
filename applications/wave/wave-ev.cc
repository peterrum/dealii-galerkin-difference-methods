#include <deal.II/base/mpi.h>

#include <deal.II/lac/lapack_full_matrix.h>

#include <gdm/wave/discretization.h>
#include <gdm/wave/mass.h>
#include <gdm/wave/stiffness.h>

#include <fstream>

using namespace dealii;

template <typename MatrixType>
void
compute_condition_number(const MatrixType &M_in,
                         const bool        rescale_matrix = false)
{
  using Number = typename MatrixType::value_type;

  LAPACKFullMatrix<Number> M;

  M.copy_from(M_in);

  if (rescale_matrix)
    {
      LAPACKFullMatrix<double> diagonal(M.m(), M.n());
      LAPACKFullMatrix<double> PA(M.m(), M.n());

      for (unsigned int i = 0; i < diagonal.m(); ++i)
        diagonal(i, i) = (M(i, i) == 0.0) ? 0.0 : (1.0 / M(i, i));

      diagonal.mmult(PA, M);

      M = PA;
    }

  M.compute_eigenvalues();

  std::vector<Number> eigenvalues;
  for (unsigned int i = 0; i < M.m(); ++i)
    eigenvalues.push_back(M.eigenvalue(i).real());
  std::sort(eigenvalues.begin(), eigenvalues.end());

  if (true)
    eigenvalues.erase(std::remove(eigenvalues.begin(), eigenvalues.end(), 1.0),
                      eigenvalues.end());

  std::cout << "condition number: " << eigenvalues.back() / eigenvalues.front()
            << std::endl;

  // std::cout << "eigenvalues:" << std::endl;
  // for (const auto i : eigenvalues)
  //   std::cout << i << " ";
  // std::cout << std::endl;
  // std::cout << std::endl;
}



template <typename MatrixType>
void
compute_max_generalized_eigenvalues_symmetric(const MatrixType &S_in,
                                              const MatrixType &M_in)
{
  using Number = typename MatrixType::value_type;

  LAPACKFullMatrix<Number> M;
  LAPACKFullMatrix<Number> S;

  M.copy_from(M_in);
  S.copy_from(S_in);

  std::vector<Vector<Number>> eigenvectors;
  std::vector<Number>         eigenvalues;

  S.compute_generalized_eigenvalues_symmetric(M, eigenvectors);

  for (unsigned int i = 0; i < S.m(); ++i)
    eigenvalues.push_back(S.eigenvalue(i).real());
  std::sort(eigenvalues.begin(), eigenvalues.end());

  std::cout << "max ev(M\\S): " << eigenvalues.back() << std::endl;

  // std::cout << "eigenvalues:" << std::endl;
  // for (const auto i : eigenvalues)
  //   std::cout << i << " ";
  // std::cout << std::endl;
  // std::cout << std::endl;
}



template <typename MatrixType>
void
write_matrix_to_file(const MatrixType  &M_in,
                     const std::string &file_name,
                     const bool         write_binary_file)
{
  const auto flags =
    write_binary_file ? (std::ios::out | std::ios::binary) : (std::ios::out);
  ;

  std::ofstream file(file_name, flags);

  AssertThrow(file.is_open(), ExcInternalError());

  for (const auto &entry : M_in)
    {
      if (flags & std::ios::binary)
        {
          unsigned int row    = entry.row();
          unsigned int column = entry.column();
          double       value  = entry.value();

          file.write((char *)&row, sizeof(unsigned int));
          file.write((char *)&column, sizeof(unsigned int));
          file.write((char *)&value, sizeof(double));
        }
      else
        {
          file << entry.row() << " " << entry.column() << " " << entry.value()
               << std::endl;
        }
    }

  file.close();
}



struct MyParameters
{
  bool compute_kappa_M = false;
  bool compute_kappa_S = false;
  bool compute_gev     = false;
  unsigned int ghost             = 1;
  bool        write_M           = false;
  bool        write_S           = false;
  std::string file_prefix       = "";
  bool        write_binary_file = true;
  bool        rescale_matrix    = false;
};



template <unsigned int dim>
void
parse_parameters(int              argc,
                 char           **argv,
                 Parameters<dim> &params,
                 MyParameters    &my_params)
{
  double       scale             = 1.0;
  double       radius            = 1.0;
  unsigned int fe_degree         = 5;
  unsigned int n_subdivisions_1D = 100;
  double       alpha             = -1.0;
  bool         align             = false;

  for (int i = 1; i < argc;)
    {
      std::string label(argv[i]);

      if (label == "--scale")
        {
          scale = std::atof(argv[i + 1]);
          i += 2;
        }
      else if (label == "--disable_ghost_penalty")
        {
          scale = 0.0;
          i += 1;
        }
      else if (label == "--radius")
        {
          radius = std::atof(argv[i + 1]);
          i += 2;
        }
      else if (label == "--compute_kappa_m")
        {
          my_params.compute_kappa_M = true;
          i += 1;
        }
      else if (label == "--compute_kappa_s")
        {
          my_params.compute_kappa_S = true;
          i += 1;
        }
      else if (label == "--compute_gev")
        {
          my_params.compute_gev = true;
          i += 1;
        }
      else if (label == "--write_m")
        {
          my_params.write_M = true;
          i += 1;
        }
      else if (label == "--write_s")
        {
          my_params.write_S = true;
          i += 1;
        }
      else if (label == "--file_prefix")
        {
          my_params.file_prefix = std::string(argv[i + 1]);

          if (my_params.file_prefix != "")
            my_params.file_prefix += "_";

          i += 2;
        }
      else if (label == "--fe_degree")
        {
          fe_degree = std::atoi(argv[i + 1]);
          i += 2;
        }
      else if (label == "--n_subdivisions")
        {
          n_subdivisions_1D = std::atoi(argv[i + 1]);
          i += 2;
        }
      else if (label == "--write_ascii")
        {
          my_params.write_binary_file = false;
          i += 1;
        }
      else if (label == "--alpha")
        {
          alpha = std::atof(argv[i + 1]);
          i += 2;
        }
      else if (label == "--align")
        {
          align = true;
          i += 1;
        }
      else if (label == "--ghost")
        {
          my_params.ghost = std::atoi(argv[i + 1]);
          i += 2;
        }
      else if (label == "--rescale_matrix")
        {
          my_params.rescale_matrix = true;
          i += 1;
        }
      else
        {
          AssertThrow(false, ExcNotImplemented());
        }
    }

  unsigned int n_relevant_cells = numbers::invalid_unsigned_int;

  if ((alpha >= 0.0) && align)
    {
      const auto h = 1.21 / (n_subdivisions_1D / 2);

      n_relevant_cells = 2 * std::floor(radius / h);
      radius           = h * (n_relevant_cells / 2 - alpha);

      params.mapping_q_cache_function = [radius](const auto p) {
        auto pp = p;

        pp[0] = (p[0] >= 0.0 ? +1.0 : -1.0) * std::min(std::abs(p[0]), radius);

        return pp;
      };

      radius = 2.0;
    }
  else if (alpha >= 0.0)
    {
      auto h = 1.21 / (n_subdivisions_1D / 2);

      n_relevant_cells = 2 * std::floor(radius / h);
      radius           = h * (n_relevant_cells / 2 - alpha);
      n_relevant_cells = n_subdivisions_1D;
    }
  else
    n_relevant_cells = n_subdivisions_1D;

  // general settings
  params.fe_degree    = fe_degree;
  params.n_components = 1;

  // geometry
  params.n_subdivisions_1D = n_relevant_cells;
  params.geometry_left     = -1.21 / n_subdivisions_1D * n_relevant_cells;
  params.geometry_right    = +1.21 / n_subdivisions_1D * n_relevant_cells;

  // mass matrix
  params.ghost_parameter_M = scale * 0.25 * std::sqrt(3.0);

  // stiffness matrix
  params.ghost_parameter_A      = scale * 0.50 * std::sqrt(3.0);
  params.nitsche_parameter      = 5.0 * params.fe_degree;
  params.function_interface_dbc = {};
  params.function_rhs           = {};

  // level set field
  const auto make_level_set =
  [radius](const unsigned int domain_idx) -> std::shared_ptr<Function<dim>> {
    return std::make_shared<ScalarFunctionFromFunctionObject<dim>>(
      [domain_idx, radius](const auto &p) -> double {
        switch (domain_idx)
          {
            case 0:
              // return std::abs(p[0]) - radius;
              return p[0] - radius;
            case 1:
              return -p[0];
            default:
              AssertThrow(false, ExcNotImplemented());
              return 0.0;
          }
      });
  };
  params.level_set_fe_degree = params.fe_degree;
  // params.level_set_function =
  //   std::make_shared<Functions::SignedDistance::Sphere<dim>>(Point<dim>(),
  //                                                            radius);
  params.level_set_function=make_level_set(0);
}



int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  using Number           = double;
  const unsigned int dim = 1;

  Parameters<dim> params;
  MyParameters    my_params;

  parse_parameters(argc, argv, params, my_params);

  Discretization<dim, Number>          discretization;
  // MassMatrixOperator<dim, Number>      mass_matrix_operator(discretization);
  MassMatrixOperator<dim, Number>      mass_matrix_operator(discretization,
                                     NonMatching::LocationToLevelSet::inside, my_params.ghost);
  StiffnessMatrixOperator<dim, Number> stiffness_matrix_operator(
    discretization);

  discretization.reinit(params);
  mass_matrix_operator.reinit(params);
  stiffness_matrix_operator.reinit(params);

  std::ofstream out("mass_matrix.txt");
          // for (unsigned int domain_idx = 0; domain_idx < mass_matrix.size();
          //     ++domain_idx)
          //   {
              // out << "=============================\n";
              // out << "Mass matrix for domain_i = " << domain_idx << "\n";
              // out << "=============================\n";

              const auto &M = mass_matrix_operator.get_sparse_matrix();

              for (unsigned int i = 0; i < M.m(); ++i)
                {
                  for (unsigned int j = 0; j < M.n(); ++j)
                    {
                      out << M.el(i, j) << " ";
                    }
                  out << "\n";
                }

              out << "\n";
            // }
        out.close();

  if (my_params.compute_kappa_M)
    compute_condition_number(mass_matrix_operator.get_sparse_matrix(),
                             my_params.rescale_matrix);

  if (my_params.compute_kappa_S)
    compute_condition_number(stiffness_matrix_operator.get_sparse_matrix(),
                             my_params.rescale_matrix);

  if (my_params.compute_gev)
    compute_max_generalized_eigenvalues_symmetric(
      stiffness_matrix_operator.get_sparse_matrix(),
      mass_matrix_operator.get_sparse_matrix());

  if (my_params.write_M)
    write_matrix_to_file(mass_matrix_operator.get_sparse_matrix(),
                         my_params.file_prefix + "M.dat",
                         my_params.write_binary_file);

  if (my_params.write_S)
    write_matrix_to_file(stiffness_matrix_operator.get_sparse_matrix(),
                         my_params.file_prefix + "S.dat",
                         my_params.write_binary_file);
}
