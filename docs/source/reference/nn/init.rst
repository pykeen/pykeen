Initialization
==============

Using initializers
------------------

Entity and relation representations are initialized when a model is created. For
models with a single entity and relation representation, pass an initializer through
``entity_initializer`` or ``relation_initializer`` in ``model_kwargs`` when using
:func:`pykeen.pipeline.pipeline`, or directly to the model constructor. Initializers
can be names resolved by the initializer resolver, such as ``"xavier_uniform_"``, or
callables that accept the tensor being initialized.

To use pretrained or otherwise externally produced embeddings, wrap a tensor with
:class:`pykeen.nn.init.PretrainedInitializer` and pass it as shown below:

.. code-block:: python

    from pykeen.nn.init import PretrainedInitializer
    from pykeen.pipeline import pipeline

    # The first dimension must equal the number of training entities, and each
    # row must follow the entity-ID order of the training triples factory.
    entity_initializer = PretrainedInitializer(tensor=pretrained_entity_embeddings)

    result = pipeline(
        dataset="nations",
        model="TransE",
        model_kwargs={
            "embedding_dim": pretrained_entity_embeddings.shape[1],
            "entity_initializer": entity_initializer,
        },
    )

The tensor's shape must match the representation expected by the model. In
particular, its first dimension corresponds to entity or relation IDs, not to the
labels themselves. Use the mappings on the dataset's training triples factory, such
as :attr:`pykeen.triples.TriplesFactory.entity_id_to_label`, to verify this order.
For label-derived entity embeddings,
:class:`pykeen.nn.init.LabelBasedInitializer` provides a constructor that obtains
labels directly from a triples factory.

Some models have multiple representations or use model-specific initializer
arguments. Consult the model's API documentation and
:doc:`/howto/extending_models` when customizing those representations.

API reference
-------------

.. automodapi:: pykeen.nn.init
    :no-heading:
    :include-all-objects:
