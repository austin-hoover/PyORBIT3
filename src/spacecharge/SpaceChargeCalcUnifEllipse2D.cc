#include "SpaceChargeCalcUnifEllipse2D.hh"

#include <cmath>
#include <stdexcept>

#include "orbit_mpi.hh"
#include "wrap_mpi_comm.hh"

using unif_ellipse_2d::EllipseStack;

SpaceChargeCalcUnifEllipse2D::SpaceChargeCalcUnifEllipse2D(int nEllipses)
    : CppPyWrapper(NULL), stack(nEllipses)
{
}

void SpaceChargeCalcUnifEllipse2D::bunchAnalysis(Bunch* bunch)
{
    stack.clear();
    const unif_ellipse_2d::SourceSummary summary = unif_ellipse_2d::summarizeSources(bunch);
    if (summary.total == 0.)
        return;

    // Weighted rms bunch length, centered to avoid cancellation.
    const unif_ellipse_2d::Weights weight(bunch);
    double local = 0., variance = 0.;
    for (int i = 0, n = bunch->getSize(); i < n; ++i)
    {
        const double z = bunch->z(i) - summary.zMean;
        local += weight(i) * z * z;
    }
    ORBIT_MPI_Allreduce(&local, &variance, 1, MPI_DOUBLE, MPI_SUM,
                        bunch->getMPI_Comm_Local()->comm);
    const double bunchLength = std::sqrt(12.0 * variance / summary.total);
    if (!std::isfinite(bunchLength) || bunchLength <= 0.)
        throw std::invalid_argument("rms bunch length <= 0");

    std::vector<EllipseStack> stacks(1, stack);
    std::vector<double> totals;
    unif_ellipse_2d::fit(bunch, std::vector<unif_ellipse_2d::Deposit>(), stacks, totals, false);
    stack = stacks[0];
    stack.scaleCharge(1. / bunchLength);
}

void SpaceChargeCalcUnifEllipse2D::calculateField(double x, double y, double& ex, double& ey) const
{
    stack.calculateField(x, y, ex, ey);
}

void SpaceChargeCalcUnifEllipse2D::trackBunch(Bunch* bunch, double length)
{
    if (!std::isfinite(length))
        throw std::invalid_argument("length must be finite");
    const double beta = bunch->getSyncPart()->getBeta();
    const double gamma = bunch->getSyncPart()->getGamma();
    if (!std::isfinite(beta) || beta <= 0. || !std::isfinite(gamma))
        throw std::invalid_argument(
            "the synchronous particle must have positive finite kinetic energy");
    bunchAnalysis(bunch);
    const double factor =
        2. * length * bunch->getClassicalRadius() / (beta * beta * gamma * gamma * gamma);
    for (int i = 0; i < bunch->getSize(); ++i)
    {
        double ex, ey;
        stack.calculateField(bunch->x(i) - stack.xCenter, bunch->y(i) - stack.yCenter, ex, ey);
        bunch->xp(i) += factor * ex;
        bunch->yp(i) += factor * ey;
    }
}

int SpaceChargeCalcUnifEllipse2D::getNEllipses() const
{
    return static_cast<int>(stack.shells.size());
}

void SpaceChargeCalcUnifEllipse2D::getEllipseParameters(int index, double& a, double& b,
                                                        double& q) const
{
    if (index < 0 || index >= getNEllipses())
        throw std::out_of_range("ellipse index out of range");
    a = stack.shells[index].a;
    b = stack.shells[index].b;
    q = stack.shells[index].q;
}

void SpaceChargeCalcUnifEllipse2D::getCenter(double& x, double& y) const
{
    x = stack.xCenter;
    y = stack.yCenter;
}

double SpaceChargeCalcUnifEllipse2D::getAngle() const
{
    return stack.angle;
}
