import numpy as np
import math as m
import lazyfit.utility as utility
import types
import scipy.stats
import lazyfit.models as models
import inspect

pi = np.pi
inf = float('inf')

###########################################
#### create class for fit models
###########################################

class LazyFitModel2d:
	'''Class for containg fitmodels. '''

	def __init__(self, name, f, guess=None, bounds=None, math_string=None, description=None ):
		self.name = name # string containing model name
		self.f = f # function for evaluating model
		self.string = math_string # string with math expression
		self.guess = guess # function for getting guess
		self.bounds = bounds # function for getting bounds
		self.description = description # additional description

	def get_param_names(self):
		'''return dictionary with names of fit parameters'''
		return inspect.getfullargspec(self.f).args[2::]  # get fit function arguments but without 'x' and 'y' which is always first arguments

	def __repr__(self):
		'''show some usefull information when printing the model object in the terminal'''
		return f'<LazyFitModel2d "{self.name}". Fit parameters: {self.get_param_names()}.'

###########################################
# Two dimensional Gaussian with covariance term
###########################################

def _func_gaussian2d(x, y, A, x0, y0, sx, sy, p, B):
	"""Bivariate gaussian plus background

	Parameters:
	x	xdata
	y	ydata
	A	amplitude
	x0 	mean in x
	y0 	mean in y
	sx 	x standard deviation
	sy 	y standard deviation
	p	linear correlation coeffecient
	B	background"""

	# the fit bounds allow sx and sy down to 0 and p up to +-1, and on these bounds
	# the covariance matrix is singular, making scipy.stats.multivariate_normal
	# raise a LinAlgError. floor the widths at a tiny fraction of the axis span, and
	# add a small fraction of the mean variance to the diagonal of the covariance
	# matrix, so that it stays strictly positive definite for any parameters the
	# fitter may evaluate. both modifications are orders of magnitude below any
	# physically meaningful scale and do not affect well-behaved fits
	sx = np.clip(sx, 1e-12 * (np.max(x) - np.min(x)), None)
	sy = np.clip(sy, 1e-12 * (np.max(y) - np.min(y)), None)
	p = np.clip(p, -1, 1)

	cov = np.array([[sx**2, sx*sy*p],[sx*sy*p, sy**2]]) # covariance matrix
	cov = cov + 1e-8 * np.trace(cov) / 2 * np.eye(2)
	xy = np.array([x.ravel(),y.ravel()]).transpose()

	res =  A * scipy.stats.multivariate_normal.pdf(xy, mean=[x0,y0], cov=cov)/scipy.stats.multivariate_normal.pdf((0,0), mean=[0,0], cov=cov) + B
	return np.resize(res, x.shape) # imitate size of x

def _guess_gaussian2d(x, y, z):
	# TODO use some built in function

	B = np.min(z)
	A = np.max(z) - B

	# estimate mean and std of x
	x_projec = np.sum(z, axis=0) # project onto x axis
	[_, x0, x_FWHM, _] = models.peak_finder(x, x_projec)

	# do the same for y
	y_projec = np.sum(z, axis=1)
	[_, y0, y_FWHM, _] = models.peak_finder(y, y_projec)

	# peak_finder returns FWHM = 0 when the profile never drops below half maximum
	# within the data range, e.g. when the peak is broader than the scanned axis.
	# fall back to the full axis span in that case, as a zero width would give a
	# singular covariance matrix in the fit model
	if x_FWHM <= 0:
		x_FWHM = np.max(x) - np.min(x)
	if y_FWHM <= 0:
		y_FWHM = np.max(y) - np.min(y)

	return [A, x0, y0, x_FWHM/2.35, y_FWHM/2.35, 0, B]  # convert FWHM to standard deviation

def _bounds_gaussian2d(x, y, z):
	# assume peak to be withing x data, define sigma to be positive
	lb = [-inf, np.min(x), np.min(y), 0, 0, -1, -inf ]
	ub = [inf, np.max(x), np.max(y), inf, inf, 1, inf]
	return lb, ub

gaussian2d = LazyFitModel2d('gaussian2d', _func_gaussian2d, _guess_gaussian2d, _bounds_gaussian2d, 'Bivariate gaussian')
