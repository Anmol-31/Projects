$(document).ready(function () {
    $('#addBtn').click(function () {
      const task = $('#taskInput').val().trim();
      if (task !== '') {
        const newTask = $('<li></li>').text(task);
  
        const delBtn = $('<button></button>')
          .text('❌')
          .click(function () {
            $(this).parent().remove();
          });
  
        newTask.append(delBtn);
  
        newTask.click(function () {
          $(this).toggleClass('completed');
        });
  
        $('#taskList').append(newTask);
        $('#taskInput').val('');
      }
    });
  
    // Allow Enter key to add task
    $('#taskInput').keypress(function (e) {
      if (e.which === 13) {
        $('#addBtn').click();
      }
    });
  });
  