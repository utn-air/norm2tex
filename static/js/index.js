function showMaterialTab(index) {
  const buttons = document.querySelectorAll('#material-buttons .button');
  const panes = document.querySelectorAll('#material-tab-content .material-tab-pane');
  buttons.forEach((button, i) => {
    button.classList.toggle('is-dark', i === index);
    button.classList.toggle('is-light', i !== index);
  });
  panes.forEach((pane, i) => pane.classList.toggle('active', i === index));
}
