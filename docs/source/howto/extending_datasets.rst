Extending the Datasets
======================

While the core of PyKEEN uses the :class:`~pykeen.triples.TriplesFactory` for handling sets of triples, the definition
of a training, validation, and testing trichotomy for a given dataset is very useful for reproducible benchmarking. The
internal :class:`~pykeen.datasets.base.Dataset` class can be considered as a three-tuple of datasets (though it's
implemented as a class such that it can be extended). There are several datasets included in PyKEEN already, each coming
from sources that look different. This tutorial gives some insight into implementing your own Dataset class.

Pre-split Datasets
------------------

Unpacked Remote Dataset
~~~~~~~~~~~~~~~~~~~~~~~

Use this tutorial if you have three separate URLs for the respective training, testing, and validation sets that are
each 3 column TSV files. A good example can be found at https://github.com/ZhenfengLei/KGDatasets/tree/master/DBpedia50.
There's a base class called :class:`~pykeen.datasets.base.UnpackedRemoteDataset` that can be used to wrap it like the
following:

.. literalinclude:: /examples/howto/extending_datasets.py
    :lines: 4-21

Unsplit Datasets
----------------

Use this tutorial if you have a single URL for a TSV dataset that needs to be automatically split into training,
testing, and validation. A good example can be found at https://github.com/hetio/hetionet/raw/master/hetnet/tsv. There's
a base class called :class:`~pykeen.datasets.base.SingleTabbedDataset` that can be used to wrap it like the following:

.. literalinclude:: /examples/howto/extending_datasets.py
    :lines: 25-35

The value for `URL` can be anything that can be read by :func:`pandas.read_csv`. Additional options can be passed
through to the reading function, such as ``sep=','``, with the keyword argument ``read_csv_kwargs=dict(sep=',')``. Note
that the default separator for Pandas is a comma, but PyKEEN overrides it to be a tab, so you'll have to explicitly set
it if you want a comma. Since there's a random aspect to this process, you can also set the seed used for splitting with
the ``random_state`` keyword argument.

Registering a Dataset
---------------------

How a dataset gets registered with ``pykeen.datasets.dataset_resolver``, such that it can be used by name, e.g.,
``pipeline(dataset="hetionet", ...)``, depends on where it lives.

**Inside PyKEEN.** The resolver automatically contains all subclasses of :class:`~pykeen.datasets.Dataset` which are
imported in :mod:`pykeen.datasets`. Import your class in ``src/pykeen/datasets/__init__.py``, add it to ``__all__``, and
run ``pykeen readme`` (or ``tox -e readme-build``) to update the dataset table in ``README.md``. Before you start
implementing, please open an issue to discuss the dataset, cf. the `contributing guide
<https://github.com/pykeen/pykeen/blob/master/CONTRIBUTING.md>`_.

**In your own package.** Use the ``pykeen.datasets`` group of Python entrypoints in your package's ``pyproject.toml``.
The key on the left side of the equals sign is the name for the dataset, and the right side is the path to the module, a
colon ``:``, and the name of the class:

.. code-block:: toml

    [project.entry-points."pykeen.datasets"]
    my_dataset = "my_package.datasets:MyDataset"

After installing your package, PyKEEN finds the dataset automatically.
