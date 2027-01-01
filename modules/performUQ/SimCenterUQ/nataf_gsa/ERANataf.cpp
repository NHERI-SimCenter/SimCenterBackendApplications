/* *****************************************************************************
Copyright (c) 2016-2017, The Regents of the University of California (Regents).
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and documentation are those
of the authors and should not be interpreted as representing official policies,
either expressed or implied, of the FreeBSD Project.

REGENTS SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE.
THE SOFTWARE AND ACCOMPANYING DOCUMENTATION, IF ANY, PROVIDED HEREUNDER IS
PROVIDED "AS IS". REGENTS HAS NO OBLIGATION TO PROVIDE MAINTENANCE, SUPPORT,
UPDATES, ENHANCEMENTS, OR MODIFICATIONS.

*************************************************************************** */

/**
 *  @author  Sang-ri Yi
 *  @date    8/2021
 *  @section DESCRIPTION
 *  ERAnataf class - translated to c++ from the work of Engineering Risk Analysis Group at Technical University of Munich
 *  https://www.bgu.tum.de/en/era/software/eradist/
 */

#include "ERANataf.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
// boost::random distributions, not std:: ones: the std:: distributions (and std::shuffle) are
// implementation defined, so with the same seed libstdc++ (Linux), libc++ (macOS) and MSVC
// gave different samples. The boost ones give the same values on every platform.
#include <boost/random/normal_distribution.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <filesystem>
#include "nlopt.hpp"
#include <thread> // This is necessary for std::this_thread

//#include <chrono>

//
// run a command and wait for it to finish, used to run the model
//  - on macOS system() runs only one command at a time, even if called from different
//    threads, so there the models would not run in parallel
//

#ifdef __APPLE__

#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>

extern char **environ;

static int runCommand(const char *command)
{
	char *const args[] = { (char *)"sh", (char *)"-c", (char *)command, NULL };
	pid_t pid;
	if (posix_spawn(&pid, "/bin/sh", NULL, NULL, args, environ) != 0)
		return -1;

	int status = -1;
	while (waitpid(pid, &status, 0) == -1 && errno == EINTR)
		;
	return status;
}

#else

static int runCommand(const char *command)
{
	return system(command);
}

#endif

double natafObjec(unsigned n, const double* rho0, double* grad, void* my_func_data);
using boost::math::normal;

ERANataf::ERANataf() {}

ERANataf::ERANataf(jsonInput inp, int procno)
{
	if (inp.uqMethod.compare("Import Data Files") == 0) {
		return;
	}


    //
    // Sample generator
    //

    std::mt19937 generator_tmp(inp.rseed);
    generator = generator_tmp;

#ifdef MPI_RUN
    std::cout << "Nataf is running MPI" <<std::endl;
#else
    std::cout << "Nataf is running OpenMP" <<std::endl;
#endif

	//
	//	Define Marginal Distributions & corr
	//
	this->nrv = inp.nrv;

	vector<ERADist> M(nrv);
	for (int i = 0; i < nrv; i++)
	{
		M[i] = *new ERADist(inp.distNames[i], inp.opts[i], inp.vals[i], inp.adds[i], inp.addStrs[i], procno);
	}
	vector<vector<double>> Rhox = inp.corr;

	if (procno==0) {
		std::cout << "[RhoxExt]" << std::endl;
		for (int nri = 0; nri < nrv; nri++)
		{
			for (int nrj = 0; nrj < nrv; nrj++)
				printf("%3.2f  ", Rhox[nri][nrj]);
			printf("\n");
		}
		printf("\n");
	}
	this->M = M;


	//M_ = M;
	// initialize Rhoz = eye(nrv)
	for (int nr = 0; nr < nrv; nr++)
	{
		vector<double> Rhoz_row(nrv, 0.0);
		Rhoz_row[nr] = 1.0;
		Rhoz.push_back(Rhoz_row);
	}


	// Grid points
	int ngrid = 256;
	double zmax = 8.;
	double zmin = -zmax;

	vector<double> points;
	vector<double> weights;
	quadGL(ngrid, zmin, zmax, *&points, *&weights);
	vector<vector<double>> fxiTmp(nrv, vector<double>(ngrid, 0.0));

	// Nataf
	for (int nri = 0; nri < nrv; nri++)
	{
		auto mydisti = M[nri].theDist;
		string namei = mydisti->getName();
		double meani = mydisti->getMean();
		double stdi  = mydisti->getStd();

		for (int nrj = 0; nrj < nri; nrj++)
		{
			auto mydistj = M[nrj].theDist;
			string namej = mydistj->getName();
			double meanj = mydistj->getMean();
			double stdj  = mydistj->getStd();

			double Rhoxij = Rhox[nri][nrj];
			if (Rhoxij == 0)
			{
				continue;
			}
			else if ((namei.compare("normal") == 0) && (namej.compare("normal") == 0))
			{
				Rhoz[nri][nrj] = Rhoxij;
				Rhoz[nrj][nri] = Rhoxij;
				continue;
			}
			else if ((namei.compare("normal") == 0) && (namej.compare("lognormal") == 0))
			{
				double Vj = stdj / meanj;
				Rhoz[nri][nrj] = Rhoxij * Vj / sqrt(log(1.0 + Vj * Vj));
				Rhoz[nrj][nri] = Rhoz[nri][nrj];
				continue;
			}
			else if ((namei.compare("lognormal") == 0) && (namej.compare("normal") == 0))
			{
				double Vi = stdi / meani;
				Rhoz[nri][nrj] = Rhoxij * Vi / sqrt(log(1.0 + Vi * Vi));
				Rhoz[nrj][nri] = Rhoz[nri][nrj];
				continue;
			}
			else if ((namei.compare("lognormal") == 0) && (namej.compare("lognormal") == 0))
			{
				double Vj = stdj / meanj;
				double Vi = stdi / meani;
				Rhoz[nri][nrj] = (log(1.0 + Rhoxij * Vi * Vj) / sqrt(log(1.0 + Vi * Vi) * log(1 + Vj * Vj)));
				Rhoz[nrj][nri] = Rhoz[nri][nrj];
				continue;
			}
			else
			{
				// solving Nataf euqtion
				double Rhozij[1] = { Rhoxij };

				if (fxiTmp[nri][0] ==0)
					for (int ng = 0; ng < ngrid; ng++)
						fxiTmp[nri][ng] = (mydisti->getQuantile(cdf(stdNorm, points[ng])) - meani) / (stdi) *weights[ng];

				if (fxiTmp[nrj][0] == 0)
					for (int ng = 0; ng < ngrid; ng++)
						fxiTmp[nrj][ng] = (mydistj->getQuantile(cdf(stdNorm, points[ng])) - meanj) / (stdj) * weights[ng];

				my_NatafInfo addVars;
				addVars.points = points;
				addVars.fxii = fxiTmp[nri];
				addVars.fxij = fxiTmp[nrj];

				addVars.Rhoxij = Rhoxij;
				addVars.ngrid = ngrid;

				// optimization
				double lb[1] = { -1. };
				double ub[1] = { 1. };
				nlopt_opt optim = nlopt_create(NLOPT_LN_BOBYQA, 1); // derivative-free algorithm
				nlopt_set_upper_bounds(optim, ub);

				nlopt_set_min_objective(optim, natafObjec, &addVars);
				nlopt_set_xtol_rel(optim, 1e-6);
				double minf; // `*`the` `minimum` `objective` `value,` `upon` `return`*`


				if (nlopt_optimize(optim, Rhozij, &minf) < 0) {
					std::string errMsg = "Error running UQ engine: Nataf optimization failed (nlopt failed)";
					theErrorFile.write(errMsg);
				}
				else if (minf > 1.e-5)
				{
					std::string errMsg = "Error running UQ engine: Nataf optimization did not converge (nlopt failed)";
					theErrorFile.write(errMsg);
				}
				else {
					//printf("found minimum at f(%g) = %0.10g\n", Rhozij[0], minf);
				}

				Rhoz[nri][nrj] = Rhozij[0];
				Rhoz[nrj][nri] = Rhozij[0];
			}
		}
	}

	RhozMat = Eigen::MatrixXd(nrv, nrv);
	for (int i = 0; i < nrv; ++i) {
		for (int j = 0; j < nrv; ++j) {
			RhozMat(i, j) = Rhoz[i][j];
		}
	}

	if (nrv>0) {
	    RhozInv = RhozMat.inverse();
	}

	// Cholesky decomposition of correlation matrix
	Eigen::LLT<Eigen::MatrixXd> llt(RhozMat);

	if (llt.info() == Eigen::NumericalIssue)
	{
		std::string errMsg = "Error running UQ engine: Nataf transformation is not applicable (not positive definite)";
		theErrorFile.write(errMsg);
	}
	else {
		A = llt.matrixL(); // 'Lower'
	}

	if (procno==0) {
		std::cout << "[RhoOpt]" << std::endl;

		for (int nri = 0; nri < nrv; nri++)
		{
			for (int nrj = 0; nrj < nrv; nrj++)
				printf("%3.2f  ", RhozMat(nri,nrj));
			printf("\n");
		}
		printf("\n");
	}



	//
	// Check if the workingdir is clean. If not, clean up before OpenMP goes in
	//
	if (procno == 0) {
		try {
            auto workdir = inp.workDir;
			for (const auto& entry : std::filesystem::directory_iterator(workdir))
			{
				if (entry.path().u8string().find("workdir") != std::string::npos) {
					for (auto fname : { "driver.bat", "sc_driver.bat", "MultiModel_1_driver.bat", "MultiModel_2_driver.bat", "MultiModel_3_driver.bat","workflow_driver1.bat" }) {
						try {
							std::filesystem::permissions(entry.path().u8string() + "/" + fname, std::filesystem::perms::others_all);
						}
						catch (std::exception & e) {}
						std::filesystem::remove_all(entry.path());
					}
				}
			}
		}
		catch (std::exception & e) {}
	}


}
ERANataf::~ERANataf() {}

vector<vector<double>> ERANataf::X2U(int nmc, vector<vector<double>> x)
{
	vector<vector<double>> u(nmc, vector<double>(nrv, 0.0));
	Eigen::MatrixXd zvec(nrv, nmc);

	//normal stdNorm(0., 1.);
	for (int nr = 0; nr < nrv; nr++)
	{
		RVDist* theDist = M[nr].theDist;
		for (int ns = 0; ns < nmc; ns++)
			zvec(nr,ns) = quantile(stdNorm, theDist->getCdf(x[ns][nr]));
	}
	Eigen::VectorXd uvec = A.colPivHouseholderQr().solve(zvec);

	for (int nr = 0; nr < nrv; nr++)
	{
		for (int ns = 0; ns < nmc; ns++)
			u[ns][nr]=uvec(ns,nr);
	}
	return u;
}

vector<vector<double>> ERANataf::U2X(int nmc, vector<vector<double>> u)
{
	vector<vector<double>> x(nmc, vector<double>(nrv, 0.0));
	Eigen::MatrixXd uvec(nrv,nmc); // transpose
	for (int ns = 0 ; ns <nmc ; ns++)
	{
		for (int nr = 0; nr < nrv; nr++)
			uvec(nr,ns) = u[ns][nr];
	}

	Eigen::MatrixXd zvec = A*uvec;

	for (int nr = 0; nr < nrv; nr++)
	{
		RVDist *theDist = M[nr].theDist;
		for (int ns = 0; ns < nmc; ns++)
		{
			x[ns][nr] = theDist->getQuantile(normCdf(zvec(nr, ns)));
		}

	}
	return x;
}


double ERANataf::getJointPdf(vector<double> x)
{
	Eigen::VectorXd u(nrv);
	Eigen::VectorXd phi(nrv);
	Eigen::VectorXd f(nrv);
	for (int nr = 0; nr < nrv; nr++)
	{
		u(nr)=quantile(stdNorm, M[nr].theDist->getCdf(x[nr]));
		phi(nr)=pdf(stdNorm, u[nr]);
		f(nr)=M[nr].theDist->getPdf(x[nr]);
	}
	double phi_n = mvnpdfR(u);
	double jointPdf = 1;
	for (int nr = 0; nr < nrv; nr++)
	{
		jointPdf *= f(nr) / phi(nr) ;
	}
	jointPdf *= phi_n;
	return jointPdf;
}

double ERANataf::getJointCdf(vector<double> x)
{
	Eigen::VectorXd u(nrv);
	for (int nr = 0; nr < nrv; nr++)
	{
		u(nr) = quantile(stdNorm, M[nr].theDist->getCdf(x[nr]));
	}
	return mvncdfR(u);
}

void ERANataf::quadGL(int N, double a, double b, vector<double> &x, vector<double> &w)
{
	// Modified from ERANataf.m (Written by Greg von Winckel - 02 / 25 / 2004)

	N = N - 1;
	int N1 = N + 1;
	int N2 = N + 2;

	vector<double> y, y0, Lp;
	double maxEps = 0;
	for (int i = 0; i < N+1; i++)
	{
		// xu = linspace(-1, 1, N1)';
		double xval = 2. / (N) *i - 1.;
		double yi = cos((2. * i + 1.) * PI / (2. * N + 2.)) + (0.27 / N1) * sin(PI * xval * N / N2);
		y.push_back(yi);
		y0.push_back(2.);
		Lp.push_back(0.);
		maxEps = std::max(abs(y[i] - y0[i]), maxEps);
	}

	while (maxEps > 1.e-10)
	{
		//vector<double> L_ = 1;
		//vector<double> L = y;

		vector<double> Lold,L;
		for (int i = 0; i < N1; i++)
		{
			Lold.push_back(1.);
			L.push_back(y[i]);
		}

		for (int k = 2; k < N1 + 1; k++)
		{
			for (int i = 0; i < N1; i++)
			{
				double Lnew = ((2. * k - 1.) * y[i] * L[i] - (k - 1.) * Lold[i]) / k;
				Lold[i] = L[i];
				L[i] = Lnew;
			}
		}
		maxEps = 0;
		for (int i = 0; i < N1; i++)
		{
			Lp[i] = N2*(Lold[i]-y[i]*L[i])/(1-y[i]*y[i]);
			y0[i] = y[i];
			y[i] = y0[i] - L[i] / Lp[i];
			maxEps = std::max(abs(y[i] - y0[i]), maxEps);
		}
	}

	for (int i = 0; i < N1; i++)
	{
		x.push_back((a * (1 - y[i]) + b * (1 + y[i])) / 2);
		w.push_back((b - a) / ((1 - y[i] * y[i]) * Lp[i] * Lp[i]) * (N2 / N1) * (N2 / N1));
	}

}

double ERANataf::mvnpdfR(Eigen::VectorXd u)
{
	Eigen::VectorXd& x = u;
	double sqrt2pi = std::sqrt(2 * PI);
	double quadform = (u).transpose() * RhozInv * (u);
	double norm = std::pow(sqrt2pi, -nrv)*std::pow(RhozMat.determinant(), -0.5);

	return norm * exp(-0.5 * quadform);
}

double ERANataf::mvncdfR(Eigen::VectorXd u)
{

	if (nrv == 1)
	{
		return cdf(stdNorm, u(0));
	}
	else
	{
		// Genz, A. and F. Bretz (1999) "Numerical Computation of Multivariat t Probabilities with Application to Power Calculation of Multiple
		// Contrasts", J.Statist.Comput.Simul., 63:361-378. -

		// A is C in genz
		// a=-inf in genz
		// b=u    in genz

		std::mt19937 generator; // default seed; (std::default_random_engine is itself platform dependent)
		boost::random::uniform_real_distribution<double> distribution(0.0, 1.0);

		double errEst = 0;
		int N = 0;
		double intVal = 0.0, varSum = 0.0;
		double gam = 0.997;
		int Nmax = 200000;
		while ((errEst > 1.e-5 || N<5) && (N<Nmax))
		{
			// Initialize
			double d = 0;
			double e = cdf(stdNorm, u(0) / A(0, 0));
			double f = e - d;
			vector<double> y;
			double sumcy;

			// Loop to evaluate fq
			for (int nri = 0 ; nri < nrv-1; nri++)
			{
				double w = distribution(generator);
				y.push_back(quantile(stdNorm, (d + w * (e - d))));
				sumcy = 0.0;
				for (int nrj = 0; nrj < nri+1; nrj++)
					sumcy += A(nri + 1, nrj) * y[nrj];
				d = 0;
				e = cdf(stdNorm, (u(nri + 1) - sumcy) / A(nri + 1, nri + 1));
				f = (e - d) * f;
			}
			N++;
			varSum += (N-1)*(f-intVal) * (f - intVal)/N;
			intVal += (f-intVal)/N;
			errEst = gam * std::sqrt(varSum/N / (N - 1));
			//intsum += f(m - 1);
			//varsum += f(m - 1) * f(m - 1);
		}
		return intVal;
	}
}

double ERANataf::normCdf(double x)
{
	// from http://www.johndcook.com/cpp_phi.html
	// constants
	double a1 = 0.254829592;
	double a2 = -0.284496736;
	double a3 = 1.421413741;
	double a4 = -1.453152027;
	double a5 = 1.061405429;
	double p = 0.3275911;

	// Save the sign of x
	int sign = 1;
	if (x < 0)
		sign = -1;
	x = fabs(x) / sqrt(2.0);

	// A&S formula 7.1.26
	double t = 1.0 / (1.0 + p * x);
	double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-x * x);

	return 0.5 * (1.0 + sign * y);
}


void ERANataf::simulateAppBatch(string workflowDriver,
								string osType,
								string runType,
								jsonInput inp,
								vector<vector<double>> u,
								vector<vector<int>> resampIDs,
								vector<vector<string>> xstr,
								int numExistingDirs,
								vector<vector<double>> &x,
								vector<vector<double>> &gvals,
								int procno,
								int nproc)
{
	/*
	INPUTS
	u : samples in the standard gaussian space [nsamp x ndim]
	resampIDs : resampling indices
	xstr : x is string random variables..

	OUTPUTS
	x : samples in x space
	g : function outcome
	*/

	int nmc = u.size();

	if (inp.femAppName.compare("SurrogateGP") == 0) {
		this->simulateAppBatchSurrogate(workflowDriver, osType, runType, inp, u, resampIDs, xstr, 0, x, gvals, procno, nproc);
		// TODO: need to use numExistingDirectories for MFMC
		return;
	}
	else if (inp.femAppName.compare("unknown") == 0) {
		//*ERROR*
		//std::string errMsg = "FEM simulation model is unknown.";
		//theErrorFile.write(errMsg);
		//return;
		//EE-UQ and other apps don't use fem app name
	}

	//
	// u -> x;
	//

	//vector<vector<int>> resampIDs = resampID;
	x = U2X(nmc, u);
	std::vector<double> zero_vector(inp.nre, 0);
	for (int ns = 0; ns < nmc; ns++)
	{
		// for resampling
		x[ns].insert(x[ns].end(), zero_vector.begin(), zero_vector.end());
		for (int ng = 0; ng < inp.nreg; ng++)
		{
			for (int nr : inp.resamplingGroups[ng])
			{
				x[ns][nr] = inp.vals[nr][resampIDs[ns][ng]];
			}
		}
		// for constants
		for (int nc = 0; nc < inp.nco; nc++)
			x[ns].push_back(inp.constants[nc]);

	}

	// for discreteStr
	//vector<vector<string>> xstr = discreteStr;

	std::string copyDir = inp.workDir + "/templatedir";

	if (procno == 0) {
		//
		// Display
		//
		std::cout << "[First " << std::min(nmc, 10) << " samples]" << std::endl;
		for (int ns = 0; ns < std::min(nmc, 10); ns++)
		{
			for (int nr = 0; nr < inp.nrv; nr++)
			{
				std::cout << x[ns][nr] << "  ";
			}
			std::cout << std::endl;
		}
		std::cout << std::endl;

		std::cerr << "workdir:" << inp.workDir << "\n";
		std::cerr << "copyDir:" << copyDir << "\n";
		std::cerr << "runningFEM analysis.." << "\n\n";
		//
		// If we find result.out in the template dir. emit error;
		//

		std::string existingResultsFile = inp.workDir + "/templatedir/results.out";
		if (std::filesystem::exists(existingResultsFile)) {
			//*ERROR*
			std::string errMsg = "Error running SimCenterUQ: your template directory already contains results.out file. Please clean up the directory where input file is located.";
			theErrorFile.write(errMsg);
		}

		std::string existingParamsFile = inp.workDir + "/templatedir/params.in";
		if (std::filesystem::exists(existingParamsFile)) {
			//*ERROR*
			std::string errMsg = "Error running SimCenterUQ: your template directory already contains params.in file. Please clean up the directory where input file is located.";
			theErrorFile.write(errMsg);
		}
	}

	//
	// Run Apps
	//
	
	#ifdef MPI_RUN

		std::cout << "==================== running FEM simulations (MPI) ================" << std::endl;
		std::cout << std::endl;
		//
		// MPI
		//

		//std::cout <<"Testing here 1 \n";
		int chunkSize = std::ceil(double(nmc) / double(nproc));
		//int lastChunk = nmc - chunkSize * (nproc-1);
		double* rbuf;
		rbuf = (double*)malloc(inp.nqoi * chunkSize * nproc * sizeof(double));
		double* tmpres = (double*)malloc(inp.nqoi * chunkSize * sizeof(double));
		//std::cout <<"Testing here 2 \n";

		MPI_Barrier( MPI_COMM_WORLD); // To make sure tempdir is clean.
		for (int i = 0; i < chunkSize; i ++)
		{
			int id = chunkSize * procno + i;

			//std::cerr << "FEM simulation running in parallel: procno =" + std::to_string(procno) + " for id=" +std::to_string(id) + "\n";;
			if (id < nmc) {
				vector<double> res = simulateAppOnce(numExistingDirs+id, inp.workDir, copyDir, inp.nrv + inp.nco + inp.nre, inp.nst, inp.nqoi, inp.rvNames, { x[id] }, { xstr[id] }, workflowDriver, osType, runType)[0];

				for (int j = 0; j < inp.nqoi; j++) {
					tmpres[i * inp.nqoi + j] = res[j];
				}
			}
			else {
				for (int j = 0; j < inp.nqoi; j++) {
					// tmpres[i * inp.nqoi + j] = 0.0; // dummy
					tmpres[i * inp.nqoi + j] = std::numeric_limits<double>::quiet_NaN();
				}
			}
		}

		MPI_Allgather(tmpres, inp.nqoi* chunkSize, MPI_DOUBLE, rbuf, inp.nqoi* chunkSize, MPI_DOUBLE, MPI_COMM_WORLD);


		// save the final results

		//vector<vector<double>> gvals(nmc, std::vector<double>(inp.nqoi, 0));
		for (int i = 0; i < nmc; i++) {
			for (int j = 0; j < inp.nqoi; j++) {
				gvals[i][j] = rbuf[i * inp.nqoi + j];
			}
		}


	#else


    std::cout << "==================== running FEM simulations (OpenMP) ================" <<std::endl;
	std::cout << std::endl;

	//
	// OpenMP
	//
		int i;
		#pragma omp parallel for shared(gvals) private(i)
		for (i = 0; i < nmc; i++)
		{
			//gvals[i] = simulateAppOnce(i, inp.workDir, copyDir, inp.nrv + inp.nco + inp.nre, inp.nqoi, inp.rvNames, x[i], workflowDriver, osType, runType);
			gvals[i] = simulateAppOnce(numExistingDirs+i, inp.workDir, copyDir, inp.nrv + inp.nco + inp.nre, inp.nst, inp.nqoi, inp.rvNames, { x[i] }, { xstr[i] }, workflowDriver, osType, runType)[0];
		}

	#endif

	//X = x;
	//Xstr = xstr;
	//G = gvals;
}

vector<vector<double>> ERANataf::simulateAppOnce(int i, string workingDirs, string copyDir, int nrv_num, int nrv_str, int nqoi, vector<string> rvNames, vector<vector<double>> xss,vector<vector<string>> xst, string workflowDriver, string osType, string runType)
{
	auto nsamp = xss.size();

	//
	// (1) create "workdir.i " folder :need C++17 to use the files system namespace
	//

	string workDir = workingDirs + "/workdir." + std::to_string(i + 1);

	//std::cerr << "workDir:" + workDir + "\n";

	//
	// (2) copy files from templatedir to workdir.i
	//

	const auto copyOptions =
		std::filesystem::copy_options::update_existing
		| std::filesystem::copy_options::recursive;


	//const auto copyOptions = std::filesystem::copy_options::overwrite_existing;

	try {
		std::filesystem::copy(copyDir, workDir, copyOptions);
	} catch (std::exception & e)
	{
		std::cout << e.what() << "\n";
		std::string errMSG = "* Please clean up your working directory.*\n";

        std::cerr << errMSG << std::endl;
		//theErrorFile.write(errMSG);
	}
	//std::filesystem::current_path(workDir); //======= Not good for parallel operation

	//
	// (3) write params.in file
	//
	std::string multiModel = "MultiModel";
	string params = workDir + "/params.in";
	std::ofstream writeFile(params.data());
	if (writeFile.is_open()) {
		writeFile << std::to_string(nrv_num+ nrv_str) + "\n";
		for (int j = 0; j < nrv_num; j++) {
			writeFile << rvNames[j] + " ";

			for (int k = 0; k < nsamp ; k++)
			{
				if ((rvNames[j].compare(0, multiModel.length(), multiModel) == 0) && isInteger(xss[k][j])) {
					// if rv name starts with "MultiModel", write as integer
					writeFile << std::to_string(int(xss[k][j]));
				} else {
					writeFile << std::scientific << std::setprecision(15) << (xss[k][j]);
				}

				if (k < nsamp-1) {
					writeFile << " "; // do not add space at the end of each line
				}
			}
			writeFile << "\n";
		}
		for (int j = 0; j < nrv_str; j++) {
			writeFile << rvNames[j + nrv_num] + " ";

			for (int k = 0; k < nsamp; k++)
			{
				writeFile << "\""+ xst[k][j] + "\" "; //string with quotation mark
			}
			writeFile << "\n";
		}
		writeFile.close();
	}


	bool tryMore = true;
	auto tryStart = std::chrono::high_resolution_clock::now();
	double elapsedTime;

	std::ifstream readFile; // Declare the ifstream object

	while (tryMore) {

		//
		// (4) run workflow_driver.bat(e.g. It will make "SimCenterInput.tcl" and run OpenSees)
		//


		string workflowDriver_string = "cd \"" + workDir + "\" && \"" + workDir + "/" + workflowDriver + "\"" ;
		
		const char* workflowDriver_char = workflowDriver_string.c_str();
		runCommand(workflowDriver_char);
		
		//
		// (5) get the values in "results.out"
		//

		string results = workDir + "/results.out";
   	//std::ifstream readFile(results.data());
		readFile.open(results.data()); // Assign by opening the file

     elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - tryStart).count() / 1.e3; // seconds

     // Check if the file opened successfully or if the elapsed time exceeds 1 second
     if (readFile.is_open() || elapsedTime > 1.0) {
         tryMore = false; // Exit the loop if the file opened or if time limit exceeded
     } else {
         // Wait for a short period before retrying
         std::this_thread::sleep_for(std::chrono::milliseconds(100));
     }
	}



	if (!readFile.is_open()) {
		//*ERROR*
		std::string errMsg = "Error running FEM: results.out missing in workdir." + std::to_string(i + 1) + ".";

		// check of ops.out is created
		string messageFromFEM = workDir + "/ops.out";
		std::ifstream femFile(messageFromFEM.data());
		if (femFile.is_open()) {
			std::string msg((std::istreambuf_iterator<char>(femFile)),
				std::istreambuf_iterator<char>());
			errMsg += "\n *** Message from the FEM engine in workdir." + std::to_string(i + 1) + " says \n \"";
			errMsg += msg + "\"";
		}
		theErrorFile.write(errMsg);
	}

	vector<vector<double>> gmat_tmp;

	if (nsamp == 1) {

		vector<double> g_tmp;
		if (readFile.is_open()) {
			int j = 0;
			string g_str;
			while (readFile >> g_str)
			{
				if (g_str == "NaN")       //you could also add it with negative infinity
				{
					g_tmp.push_back(std::numeric_limits<double>::quiet_NaN());
				}
				else
				{
					g_tmp.push_back(atof(g_str.c_str()));
				}
				j++;
			}

			readFile.close();

			if (j == 0) {
				std::string errMsg = "Error running FEM: results.out file at workdir." + std::to_string(i + 1) + " is empty.";
				//theErrorFile.write(errMsg);
				// check of ops.out is created
				string messageFromFEM = workDir + "/ops.out";
				std::ifstream femFile(messageFromFEM.data());
				if (femFile.is_open()) {
					std::string msg((std::istreambuf_iterator<char>(femFile)),
						std::istreambuf_iterator<char>());
					errMsg += "\n *** Message from the FEM engine in workdir." + std::to_string(i + 1) + " says \n \"";
					errMsg += msg + "\"";
				}
				theErrorFile.write(errMsg);
			}
			if (j != nqoi) {
				//*ERROR*
				std::string errMsg = "Error reading FEM results: the number of outputs in results.out (" + std::to_string(j) + ") does not match the number of QoIs specified (" + std::to_string(nqoi) + ")";
				theErrorFile.write(errMsg);
			}
		}
		gmat_tmp = { g_tmp };
	} else {

		int ns = 0; // will increment
		if (readFile.is_open()) {

			std::string g_line, g_str;

			while (std::getline(readFile, g_line)) {
				std::istringstream buffer(g_line);

				vector<double> g_tmp;
				int nq = 0;
				while (buffer >> g_str)
				{
					if (g_str == "NaN")       //you could also add it with negative infinity
					{
						g_tmp.push_back(std::numeric_limits<double>::quiet_NaN());
					}
					else
					{
						g_tmp.push_back(atof(g_str.c_str()));
					}
					nq++;
				}

				gmat_tmp.push_back(g_tmp);

				if (nq == 0) {
					std::string errMsg = "Error running FEM: results.out file at workdir." + std::to_string(i + 1) + " is empty.";
					//theErrorFile.write(errMsg);
					// check of ops.out is created
					string messageFromFEM = workDir + "/ops.out";
					std::ifstream femFile(messageFromFEM.data());
					if (femFile.is_open()) {
						std::string msg((std::istreambuf_iterator<char>(femFile)),
							std::istreambuf_iterator<char>());
						errMsg += "\n *** Message from the FEM engine in workdir." + std::to_string(i + 1) + " says \n \"";
						errMsg += msg + "\"";
					}
					theErrorFile.write(errMsg);
				}
				if ((nqoi!=-1)&&(nq != nqoi)) {
					//*ERROR*
					std::string errMsg = "Error reading FEM results: the number of outputs in results.out (" + std::to_string(nq) + ") does not match the number of QoIs specified (" + std::to_string(nqoi) + ")";
					theErrorFile.write(errMsg);
				}
				ns++;
			}
			if (ns != nsamp) {
				std::string errMsg = "Error reading FEM results: the number of outputs in results.out (" + std::to_string(ns) + ") does not match the number of samples in written in params.in file (" + std::to_string(nsamp) + ")";
				theErrorFile.write(errMsg);
			}
		}
	}

    bool clean_workdir = false;
    if (clean_workdir) {
        auto entry = workDir;
        for (auto fname : { "driver.bat", "sc_driver.bat", "MultiModel_1_driver.bat", "MultiModel_2_driver.bat", "MultiModel_3_driver.bat","workflow_driver1.bat" }) {
            std::filesystem::permissions(entry + "/" + fname, std::filesystem::perms::others_all);
        }
        std::filesystem::remove_all(entry);
    }





	return gmat_tmp;
	//return {0.,0,};
}


void ERANataf::simulateAppBatchSurrogate(string workflowDriver,
										string osType,
										string runType,
										jsonInput inp,
										vector<vector<double>> u,
										vector<vector<int>> resampIDs,
										vector<vector<string>> xstr,
										int numExistingDirs,
										vector<vector<double>> &x,
										vector<vector<double>> &gvals,
										int procno,
										int nproc)
{
	//
	// Change from u to x;
	//
	
	//vector<vector<double>> u = U;
	//vector<vector<int>> resampIDs = resampID;

	int nmc = u.size();
	x = U2X(nmc, u);
	//vector<vector<double>> x_strs;
	std::vector<double> zero_vector(inp.nre, 0);
	for (int ns = 0; ns < nmc; ns++)
	{
		// for resampling
		x[ns].insert(x[ns].end(), zero_vector.begin(), zero_vector.end());
		for (int ng = 0; ng < inp.nreg; ng++)
		{
			for (int nr : inp.resamplingGroups[ng])
			{
				x[ns][nr] = inp.vals[nr][resampIDs[ns][ng]];
			}
		}
		// for constants
		for (int j = 0; j < inp.nco; j++)
			x[ns].push_back(inp.constants[j]);
			
	}

	// for discreteStr
	//vector<vector<string>> xstr = discreteStr;

	std::string copyDir = inp.workDir + "/templatedir";

	//
	// Display
	//
	if (procno == 0) {

		std::cout << "[First " << std::min(nmc, 10) << " samples]" << std::endl;
		for (int ns = 0; ns < std::min(nmc, 10); ns++)
		{
			for (int nr = 0; nr < inp.nrv; nr++)
			{
				std::cout << x[ns][nr] << "  ";
			}
			std::cout << std::endl;
		}
		std::cout << std::endl;

		std::cout << "workdir:" << inp.workDir << "\n";
		std::cout << "copyDir:" << copyDir << "\n";
		std::cout << "runningFEM analysis.." << "\n\n";

		//
		// If we find result.out in the template dir. emit error;
		//

		std::string existingResultsFile = inp.workDir + "/templatedir/results.out";
		if (std::filesystem::exists(existingResultsFile)) {
			//*ERROR*
			std::string errMsg = "Error running SimCenterUQ: your template directory already contains results.out file. Please clean up the directory where input file is located.";
			theErrorFile.write(errMsg);
		}

		std::string existingParamsFile = inp.workDir + "/templatedir/params.in";
		if (std::filesystem::exists(existingParamsFile)) {
			//*ERROR*
			std::string errMsg = "Error running SimCenterUQ: your template directory already contains params.in file. Please clean up the directory where input file is located.";
			theErrorFile.write(errMsg);
		}
	}

	std::cout << "==================== evaluating surrogate model ================" << std::endl;
	std::cout << std::endl;

	//
	// Evaluate surrogate
	//
	//vector<vector<double>> gvals(inp.nmc, std::vector<double>(inp.nqoi, 0));

	gvals = simulateAppOnce(0, inp.workDir, copyDir, inp.nrv + inp.nco + inp.nre, inp.nst, inp.nqoi, inp.rvNames, x, xstr, workflowDriver, osType, runType);
	   	  
	//X = x;
	//Xstr = xstr;
	//G = gvals;
}

bool ERANataf::isInteger(double a) {
	double b = round(a), epsilon = 1e-9; //some small range of error
	return (a <= b + epsilon && a >= b - epsilon);
}

void ERANataf::readBin(string filename,int ndim, vector<vector<double>> &mat, int& nsamp)
{
	// filename="C:/Users/SimCenter/Dropbox/SimCenterPC/GSAPCA/Y.bin"
	auto readStart = std::chrono::high_resolution_clock::now();

	std::ifstream fin(filename, std::ios::binary);
	if (!fin)
	{
		std::string errMsg = "Error reading data: could not find " + filename;
		theErrorFile.write(errMsg);
	}
	// Determine the file length
	fin.seekg(0, std::ios::end);
	const size_t num_elements = fin.tellg() / sizeof(float);
	fin.seekg(0, std::ios::beg);
	// Create a vector to store the data
	std::vector<float> data(num_elements);
	// Load the data
	fin.read(reinterpret_cast<char*>(&data[0]), num_elements * sizeof(float));
	
	if (num_elements % ndim != 0) {
		std::string errMsg = "Error reading " + filename + " : datasize inconsistency. Total number of entries is " + std::to_string(num_elements) + " and the dimension is " + std::to_string(ndim) + " which means the number of samples is not an integer";
		theErrorFile.write(errMsg);
	}
	else {
		nsamp = num_elements / ndim;
		std::cout << " - Found " << num_elements << " values from the binary file\n";
		std::cout << "  - Number of samples: " << nsamp << "\n";
		std::cout << "  - Dimension: " << ndim << "\n";
	}

	std::cout << " - Shaping the (nsamp x ndim) matrix...\n";
	mat.reserve(nsamp);
	for (int i = 0; i < nsamp; i++) {
		//vector<double> mattmp;
		//mattmp.reserve(ndim);
		//for (int j = 0; j < ndim; j++) {
		//	mattmp.push_back((double)data[i * ndim + j]);
		//}
		//mat.push_back(mattmp);
		vector<double> mattmp(data.begin() + ndim*i, data.begin() + ndim * (i+1));
		mat.push_back(mattmp);
	}
	data.clear();
	data.shrink_to_fit();

}

void ERANataf::readCSV(string filename, int ndim, vector<vector<double>>& mat, int& nsamp)
{
	auto readStart = std::chrono::high_resolution_clock::now();
	double readEnd;
	std::cout << "Start reading " << filename << " ... \n";

	if (!std::filesystem::exists(filename)) {
		//*ERROR*
		std::string errMsg = "Error running SimCenterUQ: file does not exist " + filename;
		theErrorFile.write(errMsg);
	}
	
	std::ifstream csv(filename);
	const std::string delimiter = ",";
	const std::string delimiter2 = " ";
	const std::string delimiter3 = "\t";
	int i = 0;
	int j; // jrv
	bool fileIsCsv = false;
	//int tenSecInterv = 10;
	for (std::string line; std::getline(csv, line); ) {

		bool header_detected = false;
		if (line[0] == '%'){
			header_detected = true;
			continue;
		}
		vector<double> mattmp; 
		mattmp.reserve(ndim);

		// split string by delimiter
		int start = 0U;
		int end = line.find(delimiter);
		j = 0;

		try {
			// if comma separated
			while (end != std::string::npos) {
				fileIsCsv = true;
				if (start != end)
				{
					mattmp.push_back(std::stod(line.substr(start, end - start)));
					j++;
				}
				start = end + delimiter.length();
				end = line.find(delimiter, start);
			}

			// if space separated
			if (j == 0) {
				end = line.find(delimiter2);
				while (end != std::string::npos) {
					fileIsCsv = true;					
					if (start != end)
					{
						mattmp.push_back(std::stod(line.substr(start, end - start)));
						j++;
					}
					start = end + delimiter2.length();
					end = line.find(delimiter2, start);
				}
			}

			// if tab separated
			if (j == 0) {
				end = line.find(delimiter3);
				while (end != std::string::npos) {
					fileIsCsv = true;
					if (start != end)
					{
						mattmp.push_back(std::stod(line.substr(start, end - start)));
						j++;
					}
					start = end + delimiter3.length();
					end = line.find(delimiter3, start);
				}
			}
			if (line.substr(start, end - start) != "")
			{
				mattmp.push_back(std::stod(line.substr(start, end - start)));
				j++;
			}
		}
		catch (std::exception & e) {
			std::string errMsg = "Error reading data: " + line.substr(start, end - start) + "is not a number";
			theErrorFile.write(errMsg);
		}

		if ((j == 0) && (i == 0)) {
			// the first row should be nonzero
			std::string errMsg = "Error reading data: Empty or not a valid textfile.";
			theErrorFile.write(errMsg);
		}
		else if ((j != ndim) && (j != 0)) {
			// j can be either zero or ndim.
			std::string errMsg = "Error reading data: the number of columns in " + filename + " (" + std::to_string(j) + ") does not match the number of dimension specified (" + std::to_string(ndim) + ")";
			theErrorFile.write(errMsg);
		}

		if (mattmp.size()!=0) {
			mat.push_back(mattmp);
			i++;
		}

		if (i == 50) {
			readEnd = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - readStart).count() / 1.e3;
			double expReadTime = readEnd * (double)nsamp / (double)50;
			if (expReadTime > 5.0) {
				// Only if the file is large, print the expected reading time
				std::cout << "  - Expected reading time: " << expReadTime << " s\n";
			}
		}

	}

	nsamp = i;
}


void ERANataf::readDataset(string inpFilePath, string outFilePath, int xdim, int ydim, string inpOption, string outOption, int& nmc, vector<vector<double>>&X, vector<vector<double>>& G )
{
	int nsampx = -1; // some arbitrary value
	int nsampy = -2;
	auto readStart = std::chrono::high_resolution_clock::now();
	double readEnd;

	//
	// Reading input data
	//

	std::cout << "Reading input datatext: " + inpFilePath+  "\n";
	if (inpOption.compare("bin") == 0)
	{
		readBin(inpFilePath, xdim, X, nsampx);
	} else if (inpOption.compare("txt") == 0) {
		readCSV(inpFilePath, xdim, X, nsampx);
	}
	else {
		std::string errMsg = "Error reading data: data table option should be either \"csv\" or \"binary\"";
		theErrorFile.write(errMsg);
	}
	readEnd = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - readStart).count() / 1.e3;
	std::cout << " - Elapsed time reading input datatext: " << readEnd << " s\n";

	//
	// Reading output data
	//

	std::cout << "Reading output datatext: " + outFilePath + "\n";
	if (outOption.compare("bin") == 0)
	{
		readBin(outFilePath, ydim, G, nsampy);
		if (nsampx != nsampy) {
			std::string errMsg = "Error reading data: datasize inconsistency between RVs and QoIs.";
			theErrorFile.write(errMsg);
		}
	}
	else if (outOption.compare("txt") == 0) {
		readCSV(outFilePath, ydim, G, nsampy);
		if (nsampx != nsampy) {
			std::string errMsg = "Error reading data: sample size inconsistency between RVs(" + std::to_string(nsampx) + ") and QoIs(" + std::to_string(nsampy) + ")";
			theErrorFile.write(errMsg);
		}
	}
	readEnd = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - readStart).count() / 1.e3;
	std::cout << " - Elapsed time reading output datatext: " << readEnd << " s\n";
	
	nmc = nsampx;
}


/*

//
//	main.cpp: (3-2) and (4-2) alternative (sequential)
//

	int nmc = inp.nmc;
	std::mt19937 generator(inp.rseed);
	std::normal_distribution<double> distribution(0.0, 1.0);

	vector<vector<double>> gvals, xvals;
	for (int ns = 0; ns < nmc; ns++)
	{
		vector<double> uval;
		for (int nr = 0; nr < inp.nrv; nr++)
			uval.push_back(distribution(generator));

		T.simulateAppSequential(osType, runType, inp, { uval }, xvals, gvals, ns);
		//std::cout<< gvals[ns][0] << " " << gvals[ns][1] << std::endl;
	}
*/

/*
void ERANataf::simulateAppSequential(string osType, string runType, jsonInput inp, vector<vector<double>> u, vector<vector<double>>& xval, vector<vector<double>>& gval, int idx)
{
	//
	// Change from u to x;
	//

	vector<vector<double>> x = U2X(1, u);
	for (int j = 0; j < inp.nco; j++)
		x[0].push_back(inp.constants[j]);

	//
	// Run Apps
	//

	std::string copyDir = inp.workDir + "/templatedir";

	//std::cerr << "workdir:" + inp.workDir + "\n";
	std::cerr << "copyDir:" + copyDir + "\n";

	//
	// (1) create "workdir.idx " folder :need C++17 to use the files system namespace
	//

	string workDir = inp.workDir + "/workdir." + std::to_string(idx + 1);

	std::cerr << "workDir:" + workDir + "\n";

	//
	// (2) copy files from templatedir to workdir.idx
	//

	const auto copyOptions =
		std::filesystem::copy_options::update_existing
		| std::filesystem::copy_options::recursive;

	//const auto copyOptions = std::filesystem::copy_options::overwrite_existing;


	try
	{
		std::filesystem::copy(copyDir, workDir, copyOptions);
	}
	catch (std::exception & e)
	{
		std::cout << e.what();
	}


	std::filesystem::current_path(workDir);


	//if (ok != true) {
	//	std::cerr << "my_nataf - could not copy files to " << workDir << "\n";
	//}


	//
	// (3) write param.in file
	//

	string params = workDir + "/params.in";
	std::ofstream writeFile(params.data());
	if (writeFile.is_open()) {
		writeFile << std::to_string(inp.nrv + inp.nco) + "\n";
		for (int j = 0; j < inp.nrv+inp.nco; j++) {
			writeFile << inp.rvNames[j] + " ";
			writeFile << std::to_string(x[0][j]) + "\n";
		}
		writeFile.close();
	}

	//
	// (4) run workflow_driver.bat(e.g. It will make "SimCenterInput.tcl" and run OpenSees)
	//

	std::string workflowDriver = "workflow_driver";
	if ((osType.compare("Windows") == 0) && (runType.compare("runningLocal") == 0))
		workflowDriver = "workflow_driver.bat";

	string workflowDriver_string = workDir + "/" + workflowDriver;

	const char* workflowDriver_char = workflowDriver_string.c_str();
	system(workflowDriver_char);

	//
	// (5) get the values in "results.out"
	//

	string results = workDir + "/results.out";
	std::ifstream readFile(results.data());

	if (!readFile.is_open()) {
		//
		*ERROR*

		std::string errMsg = "Error reading FEM results: check your inputs ";
		theErrorFile.write(errMsg);

	}

	vector<double> g_tmp(inp.nqoi);
	if (readFile.is_open()) {
		int j = 0;
		double g;
		while (readFile >> g) {
			g_tmp[j] = g;
			j++;
		}
		readFile.close();
	}

	gval.push_back(g_tmp);
	xval.push_back(x[0]);
}
*/


void ERANataf::sample(int nmc, jsonInput inp, int procno, vector<vector<double>> &uvals, vector<vector<int>> &resampIDvals, vector<vector<string>> &discreteStrSamps) {


	int nreg = inp.nreg;
	int nst = inp.nst;

	boost::random::normal_distribution<double> distribution(0.0, 1.0);

	// For random samples
	//vector<vector<double>> uvals(nmc, vector<double>(inp.nrv, 0.0));
	for (int ns = 0; ns < nmc; ns++)
	{
		for (int nr = 0; nr < inp.nrv; nr++)
			uvals[ns][nr] = distribution(generator);
	}

	// To resample  coupled datafiles.. if exists..
	//vector<vector<int>> resampIDvals(nmc, vector<int>(inp.nreg, 0.0));
	for (int nr = 0; nr < nreg; nr++) // if {0,1},{2,3}, nrg is 2
	{
		if (nmc > inp.resamplingSize[nr]) {
			boost::random::uniform_int_distribution<int> discrete_dist(0, inp.resamplingSize[nr] - 1);
			for (int ns = 0; ns < nmc; ns++)
			{
				resampIDvals[ns][nr] = discrete_dist(generator);
				if (procno == 0) std::cout << resampIDvals[ns][nr] << std::endl;
			}
		}
		else {
			std::vector<int> v(nmc); // vector with nmc ints.
			std::iota(std::begin(v), std::end(v), 0); // Fill with 0, 1, ..., 99.
			// Fisher-Yates shuffle (std::shuffle is implementation defined)
			for (int i = nmc - 1; i > 0; i--) {
				boost::random::uniform_int_distribution<int> pick(0, i);
				std::swap(v[i], v[pick(generator)]);
			}
			for (int ns = 0; ns < nmc; ns++)
			{
				resampIDvals[ns][nr] = v[ns];
				if (procno == 0) std::cout << resampIDvals[ns][nr] << std::endl;
			}

		}
	}

	//vector<vector<string>> discreteStrSamps(nmc, vector<string>(inp.nst,""));
	for (int nstr = 0; nstr < nst; nstr++) // if {0,1},{2,3}, nrg is 2
	{
		boost::random::uniform_int_distribution<int> discrete_dist(0, inp.discreteStrValues[nstr].size() - 1);

		for (int ns = 0; ns < nmc; ns++)
		{
			discreteStrSamps[ns][nstr] = inp.discreteStrValues[nstr][discrete_dist(generator)];
			if (procno == 0) std::cout << discreteStrSamps[ns][nstr] << std::endl;
		}
	}


	// To resample discrete string variables.. if exists..

	// save as
	//U = uvals; // vector<vector<double>> 
	//resampID = resampIDvals; // vector<vector<int>>
	//discreteStr = discreteStrSamps; //vector<vector<string>> 
}


double natafObjec(unsigned n, const double* rho0, double* grad, void* my_func_data)
{

	my_NatafInfo* info = (my_NatafInfo*)my_func_data;
	vector<double> points = info->points;
	vector<double> fxii = info->fxii;
	vector<double> fxij = info->fxij;
	double Rhoxij = info->Rhoxij;
	double ngrid = info->ngrid;
	const double PI = 4*atan(1);

	//normal stdNorm(0., 1.);
	double integVal = 0;
	//double rho_2xi, xi, xi2, eta, eta2, feta, fxi, bNormPdf;
	double xi, eta, feta;

	int nn = 0;
	double rho = rho0[0];
	double coef1 = 1. / (2. * (1. - rho0[0] * rho0[0]));
	double coef2 = 1. / (2. * PI * sqrt(1. - rho0[0] * rho0[0]));
	for (int ngi = 0; ngi < ngrid; ngi++)
	{
		xi = points[ngi];
		feta = fxii[ngi];
		for (int ngj = 0; ngj < ngrid; ngj++)
		{
			eta = points[ngj];
			//fxi = fxij[ngj];
			//bNormPdf = (1. / (2. * PI * sqrt(1. - rho0[0] * rho0[0])) * exp(-1. / (2. * (1. - rho0[0] * rho0[0])) * (xi * xi - 2. * rho0[0] * xi * eta + eta * eta)));
			integVal += feta * fxij[ngj] * exp(- coef1 * ((xi - eta)*(xi - eta) + 2*(1-rho)*xi*eta));
		}
	}
	integVal = coef2 * integVal;
	//printf("*");
	return abs(integVal - Rhoxij);
}

