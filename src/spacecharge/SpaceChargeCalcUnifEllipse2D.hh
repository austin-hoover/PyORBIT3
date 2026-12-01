#ifndef SC_SPACECHARGE_CALC_UNIFORM_ELLIPSE_2D_HH
#define SC_SPACECHARGE_CALC_UNIFORM_ELLIPSE_2D_HH

#include <vector>

#include "Bunch.hh"
#include "CppPyWrapper.hh"
#include "UnifEllipse2D.hh"

/** Free-space transverse space charge of nested uniform ellipses fitted to
    the whole bunch, with a constant line density total/(sqrt(12)*rms(z)). */
class SpaceChargeCalcUnifEllipse2D : public OrbitUtils::CppPyWrapper
{

public:
    explicit SpaceChargeCalcUnifEllipse2D(int nEllipses = 1);

    void trackBunch(Bunch* bunch, double length);

    void bunchAnalysis(Bunch* bunch);

    /** Field at (x, y) relative to the fitted centroid. */
    void calculateField(double x, double y, double& ex, double& ey) const;

    int getNEllipses() const;

    void getEllipseParameters(int index, double& a, double& b, double& lineDensity) const;

    void getCenter(double& x, double& y) const;

    double getAngle() const;

private:
    unif_ellipse_2d::EllipseStack stack;
};

#endif
